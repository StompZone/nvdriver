// SPDX-License-Identifier: MIT
/*
 * Native Linux dma-buf + P2PDMA export over GPU BAR1/VRAM bus addresses.
 *
 * Single- and multi-extent RM video memory exports (including batched
 * NV_ESC_EXPORT_TO_DMABUF_FD calls for >128 VMM chunks), contiguous physical
 * range coalescing, >1 GiB scatterlist segmentation, optional write-combined
 * CPU mmap, and revocation when the memory goes away. Importers must be
 * peer-to-peer capable and revocable (dma_buf_attach_revocable()), e.g. the
 * NVMe dma-buf I/O path of io_uring.
 */
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/dma-resv.h>
#include <linux/err.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>
#include "dmabuf_p2p.h"

#if defined(NV_RS_HAVE_MODULE_IMPORT_NS_STR) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0) || defined(RHEL_RELEASE_CODE)
MODULE_IMPORT_NS(DMA_BUF);
#endif

/* Keep each sg_dma_len well under U32_MAX and strictly PAGE_SIZE-aligned. */
#define NV_RS_DMABUF_MAX_SEG_SIZE (1ULL << 30)

struct nv_rs_dmabuf_priv {
    struct list_head list;
    struct mutex lock;
    struct dma_buf *dmabuf;
    struct pci_dev *pdev;
    u64 owner;
    u32 h_client;
    u32 gpu_id;
    u32 total_objects;
    u32 filled_objects;
    u64 total_size;
    u64 filled_size;
    bool allow_mmap;
    bool revoked;
    /* live importer mappings (map_dma_buf not yet unmapped); a revoke waits for 0 */
    u32 mapped;
    wait_queue_head_t unmap_wq;
    struct nv_rs_dmabuf_extent *extents;
};

static DEFINE_MUTEX(nv_rs_dmabuf_list_lock);
static LIST_HEAD(nv_rs_dmabuf_list);
static atomic_t nv_rs_dmabuf_live_count = ATOMIC_INIT(0);

static inline void nv_rs_dmabuf_invalidate(struct dma_buf *dmabuf)
{
#ifdef NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS
    dma_buf_invalidate_mappings(dmabuf);
#else
    dma_buf_move_notify(dmabuf);
#endif
}

static inline bool nv_rs_dmabuf_try_get(struct dma_buf *dmabuf)
{
    if (!dmabuf || !dmabuf->file)
        return false;
#ifdef NV_RS_HAVE_GET_FILE_ACTIVE
    return get_file_active(&dmabuf->file) != NULL;
#else
    return atomic_long_inc_not_zero(&dmabuf->file->f_count) != 0;
#endif
}

static int nv_rs_dmabuf_attach(struct dma_buf *dmabuf,
                               struct dma_buf_attachment *attachment)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    bool revoked;

    if (!attachment || !attachment->dev || !priv)
        return -EINVAL;
    /* The scatterlist carries BAR1 bus addresses with no struct page: only importers that
     * declared they handle peer-to-peer memory (importer_ops->allow_peer2peer) may map it. */
    if (!attachment->peer2peer)
        return -EOPNOTSUPP;
    /* The memory can be freed under the importer (revoke): only importers that invalidate
     * and unmap when told to may attach. A pinned importer without the callback would keep
     * its mapping for an unbounded time and the revoke could not wait for it. */
#if defined(NV_RS_HAVE_DMABUF_ATTACH_REVOCABLE)
    if (!dma_buf_attach_revocable(attachment))
        return -EOPNOTSUPP;
#elif defined(NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS)
    if (!attachment->importer_ops || !attachment->importer_ops->invalidate_mappings)
        return -EOPNOTSUPP;
#else
    if (!attachment->importer_ops || !attachment->importer_ops->move_notify)
        return -EOPNOTSUPP;
#endif

    mutex_lock(&priv->lock);
    revoked = priv->revoked;
    mutex_unlock(&priv->lock);
    return revoked ? -ENODEV : 0;
}

static void nv_rs_dmabuf_detach(struct dma_buf *dmabuf,
                                struct dma_buf_attachment *attachment)
{
    (void)dmabuf;
    (void)attachment;
}

static unsigned int nv_rs_dmabuf_count_segments_locked(const struct nv_rs_dmabuf_priv *priv)
{
    unsigned int segs = 0;
    u32 i = 0;

    while (i < priv->total_objects) {
        phys_addr_t run_phys = priv->extents[i].bar1_phys;
        u64 run_len = priv->extents[i].size;

        i++;
        while (i < priv->total_objects &&
               priv->extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
            run_len += priv->extents[i].size;
            i++;
        }
        segs += (unsigned int)DIV_ROUND_UP_ULL(run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
    }
    return segs;
}

static struct sg_table *nv_rs_dmabuf_map(struct dma_buf_attachment *attachment,
                                         enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment->dmabuf->priv;
    struct sg_table *sgt = NULL;
    struct scatterlist *sg;
    unsigned int n_segs, mapped = 0;
    u32 i = 0;
    int err;

    if (!priv)
        return ERR_PTR(-EINVAL);

    mutex_lock(&priv->lock);
    if (priv->revoked) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-ENODEV);
    }
    if (priv->total_objects == 0 ||
        priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-EINVAL);
    }

    n_segs = nv_rs_dmabuf_count_segments_locked(priv);
    if (n_segs == 0) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-EINVAL);
    }

    sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
    if (!sgt) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-ENOMEM);
    }

    err = sg_alloc_table(sgt, n_segs, GFP_KERNEL);
    if (err) {
        kfree(sgt);
        mutex_unlock(&priv->lock);
        return ERR_PTR(err);
    }

    sg = sgt->sgl;
    while (i < priv->total_objects) {
        phys_addr_t run_phys = priv->extents[i].bar1_phys;
        u64 run_len = priv->extents[i].size;

        i++;
        while (i < priv->total_objects &&
               priv->extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
            run_len += priv->extents[i].size;
            i++;
        }

        while (run_len > 0) {
            u64 chunk = min_t(u64, run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
            dma_addr_t dma_addr = dma_map_resource(attachment->dev, run_phys,
                                                   chunk, dir,
                                                   DMA_ATTR_SKIP_CPU_SYNC);
            if (dma_mapping_error(attachment->dev, dma_addr)) {
                struct scatterlist *u_sg;
                unsigned int j;

                for_each_sg(sgt->sgl, u_sg, mapped, j) {
                    dma_unmap_resource(attachment->dev, sg_dma_address(u_sg),
                                       sg_dma_len(u_sg), dir,
                                       DMA_ATTR_SKIP_CPU_SYNC);
                }
                sg_free_table(sgt);
                kfree(sgt);
                mutex_unlock(&priv->lock);
                return ERR_PTR(-EIO);
            }

            sg_assign_page(sg, NULL);
            sg->offset = 0;
            sg->length = 0;
            sg_dma_address(sg) = dma_addr;
            sg_dma_len(sg) = (unsigned int)chunk;
            mapped++;
            sg = sg_next(sg);

            run_phys += (phys_addr_t)chunk;
            run_len -= chunk;
        }
    }

    sgt->nents = mapped;
    WRITE_ONCE(priv->mapped, priv->mapped + 1);
    mutex_unlock(&priv->lock);
    return sgt;
}

static void nv_rs_dmabuf_unmap(struct dma_buf_attachment *attachment,
                               struct sg_table *sgt,
                               enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment->dmabuf->priv;
    struct scatterlist *sg;
    unsigned int i;

    if (!sgt)
        return;

    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_unmap_resource(attachment->dev, sg_dma_address(sg),
                           sg_dma_len(sg), dir, DMA_ATTR_SKIP_CPU_SYNC);
    }
    sg_free_table(sgt);
    kfree(sgt);

    if (priv) {
        mutex_lock(&priv->lock);
        if (priv->mapped) {
            WRITE_ONCE(priv->mapped, priv->mapped - 1);
            if (!priv->mapped)
                wake_up_all(&priv->unmap_wq);
        }
        mutex_unlock(&priv->lock);
    }
}

/* CPU mappings are filled in at fault time, not at mmap time: the kernel links a new VMA into
 * the file's i_mmap only after .mmap returns, so a revoke racing an mmap could not zap pages
 * inserted by .mmap itself (unmap_mapping_range would not see the VMA yet). A fault always
 * comes after the link, and it checks `revoked` under priv->lock, which the revoke sets before
 * it zaps: every page is either zapped or never inserted. */
static vm_fault_t nv_rs_dmabuf_vm_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_dmabuf_priv *priv = vma->vm_private_data;
    u64 off = (u64)vmf->pgoff << PAGE_SHIFT, cursor = 0;
    vm_fault_t ret = VM_FAULT_SIGBUS;
    u32 i;

    if (!priv)
        return VM_FAULT_SIGBUS;
    mutex_lock(&priv->lock);
    if (!priv->revoked && off < priv->total_size) {
        for (i = 0; i < priv->total_objects; i++) {
            u64 len = priv->extents[i].size;

            if (off < cursor + len) {
                phys_addr_t phys = priv->extents[i].bar1_phys + (phys_addr_t)(off - cursor);

                ret = vmf_insert_pfn(vma, vmf->address, phys >> PAGE_SHIFT);
                break;
            }
            cursor += len;
        }
    }
    mutex_unlock(&priv->lock);
    return ret;
}

static const struct vm_operations_struct nv_rs_dmabuf_vm_ops = {
    .fault = nv_rs_dmabuf_vm_fault,
};

static int nv_rs_dmabuf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    u64 req_off, req_len;
    int ret = 0;

    if (!priv)
        return -EINVAL;

    mutex_lock(&priv->lock);
    if (!priv->allow_mmap) {
        ret = -EPERM;
        goto out_unlock;
    }
    if (priv->revoked) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size) {
        ret = -EINVAL;
        goto out_unlock;
    }

    /* Shared mappings only: a private one may be COW (VM_MAYWRITE without VM_SHARED, the fd is
     * O_RDWR), and vmf_insert_pfn() BUG()s on a COW VM_PFNMAP mapping. */
    if (!(vma->vm_flags & VM_SHARED)) {
        ret = -EINVAL;
        goto out_unlock;
    }
    req_off = (u64)vma->vm_pgoff << PAGE_SHIFT;
    req_len = (u64)(vma->vm_end - vma->vm_start);
    if (req_len == 0 || req_off >= priv->total_size || req_len > priv->total_size - req_off) {
        ret = -EINVAL;
        goto out_unlock;
    }

    vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_set_word(&vma->flags, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#else
    vma->vm_flags |= VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP;
#endif
    vma->vm_ops = &nv_rs_dmabuf_vm_ops;
    vma->vm_private_data = priv;

out_unlock:
    mutex_unlock(&priv->lock);
    return ret;
}

static void nv_rs_dmabuf_release(struct dma_buf *dmabuf)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;

    if (!priv)
        return;

    mutex_lock(&nv_rs_dmabuf_list_lock);
    if (!list_empty(&priv->list))
        list_del_init(&priv->list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    atomic_dec(&nv_rs_dmabuf_live_count);
    pci_dev_put(priv->pdev);
    kvfree(priv->extents);
    mutex_destroy(&priv->lock);
    kfree(priv);
}

static const struct dma_buf_ops nv_rs_dmabuf_ops = {
    .attach = nv_rs_dmabuf_attach,
    .detach = nv_rs_dmabuf_detach,
    .map_dma_buf = nv_rs_dmabuf_map,
    .unmap_dma_buf = nv_rs_dmabuf_unmap,
    .mmap = nv_rs_dmabuf_mmap,
    .release = nv_rs_dmabuf_release,
};

static struct dma_buf *nv_rs_dmabuf_create_internal(
    struct pci_dev *pdev,
    u64 owner,
    u32 h_client,
    u32 gpu_id,
    u32 total_objects,
    u64 total_size,
    bool allow_mmap,
    const struct nv_rs_dmabuf_extent *extents,
    u32 num_extents)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct nv_rs_dmabuf_priv *priv;
    struct dma_buf *dmabuf;
    u64 batch_size = 0;
    u32 i;

    if (!pdev || !extents || total_objects == 0 ||
        total_objects > NV_RS_DMABUF_MAX_OBJECTS ||
        num_extents == 0 || num_extents > total_objects ||
        total_size == 0 || (total_size & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);

    for (i = 0; i < num_extents; i++) {
        if (extents[i].size == 0 ||
            (extents[i].size & (PAGE_SIZE - 1)) ||
            (extents[i].bar1_phys & (PAGE_SIZE - 1)))
            return ERR_PTR(-EINVAL);
        if (extents[i].size > total_size - batch_size)
            return ERR_PTR(-EINVAL);
        batch_size += extents[i].size;
    }
    if (num_extents == total_objects && batch_size != total_size)
        return ERR_PTR(-EINVAL);

    priv = kzalloc(sizeof(*priv), GFP_KERNEL);
    if (!priv)
        return ERR_PTR(-ENOMEM);

    priv->extents = kvcalloc(total_objects, sizeof(*priv->extents), GFP_KERNEL);
    if (!priv->extents) {
        kfree(priv);
        return ERR_PTR(-ENOMEM);
    }

    INIT_LIST_HEAD(&priv->list);
    mutex_init(&priv->lock);
    init_waitqueue_head(&priv->unmap_wq);
    priv->pdev = pci_dev_get(pdev);
    priv->owner = owner;
    priv->h_client = h_client;
    priv->gpu_id = gpu_id;
    priv->total_objects = total_objects;
    priv->filled_objects = num_extents;
    priv->total_size = total_size;
    priv->filled_size = batch_size;
    priv->allow_mmap = allow_mmap;
    memcpy(priv->extents, extents, (size_t)num_extents * sizeof(*extents));

    exp_info.ops = &nv_rs_dmabuf_ops;
    exp_info.size = total_size;
    exp_info.flags = O_RDWR | O_CLOEXEC;
    exp_info.priv = priv;

    dmabuf = dma_buf_export(&exp_info);
    if (IS_ERR(dmabuf)) {
        pci_dev_put(priv->pdev);
        kvfree(priv->extents);
        mutex_destroy(&priv->lock);
        kfree(priv);
        return dmabuf;
    }

    priv->dmabuf = dmabuf;
    atomic_inc(&nv_rs_dmabuf_live_count);
    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_add_tail(&priv->list, &nv_rs_dmabuf_list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    return dmabuf;
}

struct dma_buf *nv_rs_dmabuf_export_create(struct pci_dev *pdev,
                                           u64 owner,
                                           u32 h_client,
                                           u32 gpu_id,
                                           u32 total_objects,
                                           u64 total_size,
                                           bool allow_mmap,
                                           const struct nv_rs_dmabuf_extent *extents,
                                           u32 num_extents)
{
    return nv_rs_dmabuf_create_internal(pdev, owner, h_client, gpu_id, total_objects,
                                        total_size, allow_mmap, extents, num_extents);
}

int nv_rs_dmabuf_install_fd(struct dma_buf *dmabuf)
{
    int fd = dma_buf_fd(dmabuf, O_RDWR | O_CLOEXEC);

    if (fd < 0)
        dma_buf_put(dmabuf);
    return fd;
}

int nv_rs_dmabuf_export_append_fd(int fd,
                                  u64 owner,
                                  u32 h_client,
                                  u32 gpu_id,
                                  u32 total_objects,
                                  u32 index,
                                  const struct nv_rs_dmabuf_extent *extents,
                                  u32 num_extents)
{
    struct dma_buf *dmabuf;
    struct nv_rs_dmabuf_priv *priv;
    u64 batch_size = 0;
    u32 i;
    int ret = 0;

    if (fd < 0 || !extents || num_extents == 0)
        return -EINVAL;

    dmabuf = dma_buf_get(fd);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    if (dmabuf->ops != &nv_rs_dmabuf_ops || !dmabuf->priv) {
        dma_buf_put(dmabuf);
        return -EINVAL;
    }

    priv = dmabuf->priv;
    mutex_lock(&priv->lock);
    if (priv->revoked) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (priv->owner != owner || priv->h_client != h_client ||
        priv->gpu_id != gpu_id || priv->total_objects != total_objects ||
        index != priv->filled_objects ||
        num_extents > priv->total_objects - priv->filled_objects) {
        ret = -EINVAL;
        goto out_unlock;
    }

    for (i = 0; i < num_extents; i++) {
        if (extents[i].size == 0 ||
            (extents[i].size & (PAGE_SIZE - 1)) ||
            (extents[i].bar1_phys & (PAGE_SIZE - 1))) {
            ret = -EINVAL;
            goto out_unlock;
        }
        if (extents[i].size > priv->total_size - priv->filled_size - batch_size) {
            ret = -EINVAL;
            goto out_unlock;
        }
        batch_size += extents[i].size;
    }

    if (priv->filled_objects + num_extents == priv->total_objects &&
        priv->filled_size + batch_size != priv->total_size) {
        ret = -EINVAL;
        goto out_unlock;
    }

    memcpy(&priv->extents[index], extents, (size_t)num_extents * sizeof(*extents));
    priv->filled_objects += num_extents;
    priv->filled_size += batch_size;

out_unlock:
    mutex_unlock(&priv->lock);
    dma_buf_put(dmabuf);
    return ret;
}

bool nv_rs_dmabuf_has_exports(void)
{
    return atomic_read(&nv_rs_dmabuf_live_count) > 0;
}

enum nv_rs_revoke_kind {
    NV_RS_REVOKE_HANDLE = 0,
    NV_RS_REVOKE_CLIENT = 1,
    NV_RS_REVOKE_OWNER = 2,
    NV_RS_REVOKE_PDEV = 3,
};

static bool nv_rs_dmabuf_matches(const struct nv_rs_dmabuf_priv *priv,
                                 enum nv_rs_revoke_kind kind,
                                 u64 owner,
                                 u32 h_client,
                                 u32 h_memory,
                                 struct pci_dev *pdev)
{
    u32 i;

    switch (kind) {
    case NV_RS_REVOKE_HANDLE:
        /* h_memory is the object being freed: freeing it frees every object below it, so an
         * export of any memory in its subtree goes too (not only of h_memory itself). */
        if (priv->h_client != h_client)
            return false;
        if (owner != 0 && priv->owner != owner)
            return false;
        for (i = 0; i < priv->filled_objects; i++) {
            if (priv->extents[i].h_memory == h_memory ||
                nv_rs_rmapi_dmabuf_in_subtree(h_client, priv->extents[i].h_memory, h_memory))
                return true;
        }
        return false;
    case NV_RS_REVOKE_CLIENT:
        if (priv->h_client != h_client)
            return false;
        return owner == 0 || priv->owner == owner;
    case NV_RS_REVOKE_OWNER:
        return priv->owner == owner;
    case NV_RS_REVOKE_PDEV:
        return priv->pdev == pdev;
    }
    return false;
}

/* dma_buf_invalidate_mappings() returning does not mean the importers stopped (see its
 * kernel-doc): wait until the fences on the reservation object retire, then until every
 * mapping has been unmapped. Only revocable importers can attach, and they unmap in bounded
 * time after the invalidation; the NVMe dma-buf I/O path has already drained its I/O and
 * unmapped when the invalidation returns. Map refuses a revoked buffer, so the count only
 * falls. */
static void nv_rs_dmabuf_wait_idle(struct dma_buf *dmabuf, struct nv_rs_dmabuf_priv *priv)
{
#ifdef NV_RS_HAVE_DMA_RESV_USAGE
    dma_resv_wait_timeout(dmabuf->resv, DMA_RESV_USAGE_BOOKKEEP, false, MAX_SCHEDULE_TIMEOUT);
#else
    dma_resv_wait_timeout(dmabuf->resv, true, false, MAX_SCHEDULE_TIMEOUT);
#endif
    while (!wait_event_timeout(priv->unmap_wq, READ_ONCE(priv->mapped) == 0, 10 * HZ))
        pr_warn("nvidia_rs: dma-buf revoke: still waiting for %u importer mapping(s) to be unmapped\n",
                READ_ONCE(priv->mapped));
}

static void nv_rs_dmabuf_revoke_matching(enum nv_rs_revoke_kind kind,
                                         u64 owner,
                                         u32 h_client,
                                         u32 h_memory,
                                         struct pci_dev *pdev)
{
    if (!nv_rs_dmabuf_has_exports())
        return;

    for (;;) {
        struct nv_rs_dmabuf_priv *priv, *found = NULL;
        struct dma_buf *dmabuf = NULL;

        mutex_lock(&nv_rs_dmabuf_list_lock);
        list_for_each_entry(priv, &nv_rs_dmabuf_list, list) {
            bool matched;

            mutex_lock(&priv->lock);
            matched = !priv->revoked &&
                      nv_rs_dmabuf_matches(priv, kind, owner, h_client, h_memory, pdev);
            if (matched)
                priv->revoked = true;
            mutex_unlock(&priv->lock);

            if (matched) {
                found = priv;
                list_del_init(&priv->list);
                if (nv_rs_dmabuf_try_get(priv->dmabuf))
                    dmabuf = priv->dmabuf;
                break;
            }
        }
        mutex_unlock(&nv_rs_dmabuf_list_lock);

        if (!found)
            break;

        if (dmabuf) {
            dma_resv_lock(dmabuf->resv, NULL);
            nv_rs_dmabuf_invalidate(dmabuf);
            dma_resv_unlock(dmabuf->resv);
            nv_rs_dmabuf_wait_idle(dmabuf, found);
            /* Zap CPU mappings (bAllowMmap): a later access faults, sees `revoked` and gets
             * SIGBUS instead of reaching VRAM that may already belong to someone else. */
            if (dmabuf->file && dmabuf->file->f_mapping)
                unmap_mapping_range(dmabuf->file->f_mapping, 0, 0, 1);
            dma_buf_put(dmabuf);
        }
    }
}

void nv_rs_dmabuf_revoke_handle(u64 owner, u32 h_client, u32 h_memory)
{
    nv_rs_dmabuf_revoke_matching(NV_RS_REVOKE_HANDLE, owner, h_client, h_memory, NULL);
}

void nv_rs_dmabuf_revoke_client(u64 owner, u32 h_client)
{
    nv_rs_dmabuf_revoke_matching(NV_RS_REVOKE_CLIENT, owner, h_client, 0, NULL);
}

void nv_rs_dmabuf_revoke_owner(u64 owner)
{
    nv_rs_dmabuf_revoke_matching(NV_RS_REVOKE_OWNER, owner, 0, 0, NULL);
}

void nv_rs_dmabuf_revoke_pdev(struct pci_dev *pdev)
{
    nv_rs_dmabuf_revoke_matching(NV_RS_REVOKE_PDEV, 0, 0, 0, pdev);
}

struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_dmabuf_extent ext;

    if (!pdev || size == 0 || (size & (PAGE_SIZE - 1)) || (bar1_offset & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);

    bar1_start = pci_resource_start(pdev, 1);
    bar1_len = pci_resource_len(pdev, 1);
    if (!bar1_start || bar1_offset >= (u64)bar1_len || size > (u64)bar1_len - bar1_offset)
        return ERR_PTR(-ERANGE);

    ext.h_memory = 0;
    ext.bar1_phys = bar1_start + (resource_size_t)bar1_offset;
    ext.size = size;

    return nv_rs_dmabuf_create_internal(pdev, 0, 0, 0, 1, size, false, &ext, 1);
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1);

int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size)
{
    struct dma_buf *dmabuf;
    int fd;

    dmabuf = nv_rs_dmabuf_export_bar1(pdev, bar1_offset, size);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    fd = dma_buf_fd(dmabuf, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        dma_buf_put(dmabuf);
    return fd;
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1_fd);

int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_p2p_page_table *pt;
    u64 count, i;

    if (!pdev || !page_table || length == 0)
        return -EINVAL;
    if ((bar1_offset & (NV_RS_P2P_PAGE_SIZE_64KB - 1)) ||
        (length & (NV_RS_P2P_PAGE_SIZE_64KB - 1)))
        return -EINVAL;

    bar1_start = pci_resource_start(pdev, 1);
    bar1_len = pci_resource_len(pdev, 1);
    if (!bar1_start || bar1_offset >= (u64)bar1_len || length > (u64)bar1_len - bar1_offset)
        return -ERANGE;

    count = length / NV_RS_P2P_PAGE_SIZE_64KB;
    if (count == 0 || count > (1ULL << 20))
        return -EINVAL;

    pt = kzalloc(sizeof(*pt), GFP_KERNEL);
    if (!pt)
        return -ENOMEM;

    pt->pages = kcalloc((size_t)count, sizeof(struct nv_rs_p2p_page *), GFP_KERNEL);
    if (!pt->pages) {
        kfree(pt);
        return -ENOMEM;
    }

    pt->version = 0x00010000u;
    pt->page_size = NV_RS_P2P_PAGE_SIZE_64KB;
    pt->entries = (u32)count;

    for (i = 0; i < count; i++) {
        pt->pages[i] = kzalloc(sizeof(struct nv_rs_p2p_page), GFP_KERNEL);
        if (!pt->pages[i]) {
            pt->entries = (u32)i;
            nv_rs_p2p_free_page_table(pt);
            return -ENOMEM;
        }
        pt->pages[i]->physical_address =
            (u64)bar1_start + bar1_offset + i * NV_RS_P2P_PAGE_SIZE_64KB;
        pt->pages[i]->registers_volatile = 0;
    }

    *page_table = pt;
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_get_pages);

int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table)
{
    u32 i;
    if (!page_table)
        return -EINVAL;
    if (page_table->pages) {
        for (i = 0; i < page_table->entries; i++)
            kfree(page_table->pages[i]);
        kfree(page_table->pages);
    }
    kfree(page_table);
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_free_page_table);

int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table)
{
    return nv_rs_p2p_free_page_table(page_table);
}
EXPORT_SYMBOL(nv_rs_p2p_put_pages);
