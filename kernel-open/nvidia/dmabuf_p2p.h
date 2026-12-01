/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_DMABUF_P2P_H
#define NV_RS_DMABUF_P2P_H

#include <linux/types.h>

struct pci_dev;
struct dma_buf;

/* Page size enum matching NVIDIA GPUDirect RDMA P2P contract (64 KiB pages). */
#define NV_RS_P2P_PAGE_SIZE_64KB 0x00010000u

/* Upper bound on RM memory objects per exported dma-buf (mirrors stock 128-per-batch
 * multi-ioctl export up to 64K chunks = 128 GiB of 2 MiB VMM allocations). */
#define NV_RS_DMABUF_MAX_OBJECTS 65536u

struct nv_rs_p2p_page {
    u64 physical_address;
    u32 registers_volatile;
};

struct nv_rs_p2p_page_table {
    u32 version;
    u32 page_size;
    u32 entries;
    struct nv_rs_p2p_page **pages;
};

/* One resolved RM video-memory extent mapped through the GPU's BAR1 aperture. */
struct nv_rs_dmabuf_extent {
    u32 h_memory;
    phys_addr_t bar1_phys;
    u64 size;
};

/* Export a single GPU BAR1/VRAM window as a mainline Linux dma-buf for P2PDMA
 * (ConnectX RDMA NICs, NVMe GPUDirect Storage / io_uring, PCIe FPGAs). */
struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size);

/* Export a single GPU BAR1/VRAM window directly as a userspace dma-buf fd. */
int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size);

/* Create a new multi-extent dma-buf for NV_ESC_EXPORT_TO_DMABUF_FD (index == 0). Call with
 * nv_rs_rmapi_lock held, in the same critical section that resolved the extents: the dma-buf is
 * on the revoke list before the lock drops, so a free of its memory cannot slip in between.
 * Install the fd with nv_rs_dmabuf_install_fd() after dropping the lock. */
struct dma_buf *nv_rs_dmabuf_export_create(struct pci_dev *pdev,
                                           u64 owner,
                                           u32 h_client,
                                           u32 gpu_id,
                                           u32 total_objects,
                                           u64 total_size,
                                           bool allow_mmap,
                                           const struct nv_rs_dmabuf_extent *extents,
                                           u32 num_extents);

/* Install a dma-buf from nv_rs_dmabuf_export_create() as an O_CLOEXEC fd of the caller; on failure
 * the reference is dropped. */
int nv_rs_dmabuf_install_fd(struct dma_buf *dmabuf);

/* Append a subsequent batch of extents to an in-progress dma-buf fd (index > 0). Call with
 * nv_rs_rmapi_lock held, like nv_rs_dmabuf_export_create(). */
int nv_rs_dmabuf_export_append_fd(int fd,
                                  u64 owner,
                                  u32 h_client,
                                  u32 gpu_id,
                                  u32 total_objects,
                                  u32 index,
                                  const struct nv_rs_dmabuf_extent *extents,
                                  u32 num_extents);

/* Fast lockless check for whether any RM-backed dma-buf exports are currently live. */
bool nv_rs_dmabuf_has_exports(void);

/* Revoke (invalidate importer mappings, wait for their fences to retire and for every mapping
 * to be unmapped, zap CPU mappings) when backing RM memory handles, clients, file owners, or PCI devices go
 * away. Call with nv_rs_rmapi_lock held, before the memory is freed: exports are created under
 * the same lock, so none can appear between the revoke and the free. The waits take no lock
 * of this driver. revoke_handle covers h_memory and every object below it. */
void nv_rs_dmabuf_revoke_handle(u64 owner, u32 h_client, u32 h_memory);
void nv_rs_dmabuf_revoke_client(u64 owner, u32 h_client);
void nv_rs_dmabuf_revoke_owner(u64 owner);
void nv_rs_dmabuf_revoke_pdev(struct pci_dev *pdev);

/* Whether RM object h_memory of h_client is h_object or lies below it (rmapi_node.c, over the
 * Rust object table). Called by the revoke path with nv_rs_rmapi_lock held. */
bool nv_rs_rmapi_dmabuf_in_subtree(u32 h_client, u32 h_memory, u32 h_object);

/* GPUDirect RDMA P2P page-table helpers over GPU BAR1 physical bus addresses. */
int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table);
int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table);
int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table);

#endif /* NV_RS_DMABUF_P2P_H */
