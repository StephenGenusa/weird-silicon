#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PAGE_BYTES 4096U

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version;
    uint32_t mode;
    uint32_t page_bytes;
    uint32_t num_entries;
    uint32_t hidden_size;
    uint32_t intermediate_size;
} PteHeader;

typedef struct __attribute__((packed)) {
    uint32_t dst_page;
    uint32_t src_page;
} PteEntry;

int pte_open_ro(const char *path, size_t *size_out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    if (size_out) *size_out = (size_t)st.st_size;
    return fd;
}

void *pte_mmap_base(int fd, size_t size) {
    void *p = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    return (p == MAP_FAILED) ? NULL : p;
}

int pte_reset_base(void *va, int fd, size_t size) {
    void *r = mmap(va, size, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 0);
    return (r == va) ? 0 : -1;
}

int pte_apply_file(void *va, int fd, size_t size, const char *pte_path) {
    if (pte_reset_base(va, fd, size) != 0) return -1;
    FILE *f = fopen(pte_path, "rb");
    if (!f) return -2;
    PteHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -3; }
    if (memcmp(hdr.magic, "PTEADPT1", 8) != 0 || hdr.page_bytes != PAGE_BYTES) {
        fclose(f); return -4;
    }
    size_t max_pages = size / PAGE_BYTES;
    char *base = (char *)va;
    int applied = 0;
    for (uint32_t i = 0; i < hdr.num_entries; i++) {
        PteEntry e;
        if (fread(&e, sizeof(e), 1, f) != 1) { fclose(f); return -5; }
        if (e.dst_page >= max_pages || e.src_page >= max_pages) { fclose(f); return -6; }
        void *r = mmap(base + (size_t)e.dst_page * PAGE_BYTES, PAGE_BYTES, PROT_READ,
                       MAP_FIXED | MAP_SHARED, fd, (off_t)((size_t)e.src_page * PAGE_BYTES));
        if (r != base + (size_t)e.dst_page * PAGE_BYTES) { fclose(f); return -7; }
        applied++;
        if (hdr.mode == 1) {
            void *r2 = mmap(base + (size_t)e.src_page * PAGE_BYTES, PAGE_BYTES, PROT_READ,
                            MAP_FIXED | MAP_SHARED, fd, (off_t)((size_t)e.dst_page * PAGE_BYTES));
            if (r2 != base + (size_t)e.src_page * PAGE_BYTES) { fclose(f); return -8; }
            applied++;
        }
    }
    fclose(f);
    return applied;
}

int pte_munmap(void *va, size_t size) { return munmap(va, size); }
int pte_close(int fd) { return close(fd); }
