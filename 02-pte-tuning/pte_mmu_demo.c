// pte_mmu_demo.c: Native Linux MMU (4-KiB mmap MAP_FIXED|MAP_SHARED) proof for PTE-TUNING on AMD EPYC.
// Loads real BF16 Qwen3 gate_proj weights (read-only), creates 3 simultaneous virtual mappings
// (Base, Adapter A, Adapter B) over the exact same physical pages, verifies 0 bitwise discrepancy
// vs explicit copy in BF16 GEMV, benchmarks latency, verifies SHA-256 immutability, and proves
// shared physical memory via /proc/self/smaps_rollup & 3-process Pss/Shared_Clean/Private_Dirty.
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PAGE_BYTES 4096U
#define PTE_MAGIC "PTEADPT1"

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version;
    uint32_t mode;              // 0 = remap (dst -> src), 1 = swap (a <-> b)
    uint32_t page_bytes;
    uint32_t num_entries;
    uint32_t hidden_size;
    uint32_t intermediate_size;
} PteHeader;

typedef struct __attribute__((packed)) {
    uint32_t dst_page;
    uint32_t src_page;
} PteEntry;

typedef struct {
    PteHeader hdr;
    PteEntry *entries;
} PteAdapter;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static PteAdapter load_pte(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open adapter %s: %s\n", path, strerror(errno));
        exit(1);
    }
    PteAdapter ad;
    if (fread(&ad.hdr, sizeof(PteHeader), 1, f) != 1) {
        fprintf(stderr, "Failed to read header of %s\n", path);
        exit(1);
    }
    if (memcmp(ad.hdr.magic, PTE_MAGIC, 8) != 0 || ad.hdr.page_bytes != PAGE_BYTES) {
        fprintf(stderr, "Invalid PTE adapter header in %s\n", path);
        exit(1);
    }
    ad.entries = (PteEntry *)malloc((size_t)ad.hdr.num_entries * sizeof(PteEntry));
    assert(ad.entries != NULL || ad.hdr.num_entries == 0);
    if (ad.hdr.num_entries > 0) {
        if (fread(ad.entries, sizeof(PteEntry), ad.hdr.num_entries, f) != ad.hdr.num_entries) {
            fprintf(stderr, "Failed to read entries of %s\n", path);
            exit(1);
        }
    }
    fclose(f);
    return ad;
}

static int apply_pte_mmap(char *va, int fd, const PteAdapter *ad, uint32_t layer_slot, uint32_t pages_per_layer, int *applied_out) {
    uint32_t lo = layer_slot * pages_per_layer;
    uint32_t hi = lo + pages_per_layer;
    int count = 0;
    for (uint32_t i = 0; i < ad->hdr.num_entries; i++) {
        uint32_t gdst = ad->entries[i].dst_page;
        uint32_t gsrc = ad->entries[i].src_page;
        if (gdst < lo || gdst >= hi) continue;
        uint32_t ldst = gdst - lo;
        uint32_t lsrc = gsrc - lo;
        assert(lsrc < pages_per_layer);
        void *r = mmap(va + (size_t)ldst * PAGE_BYTES, PAGE_BYTES, PROT_READ,
                       MAP_FIXED | MAP_SHARED, fd, (off_t)((size_t)lsrc * PAGE_BYTES));
        if (r != va + (size_t)ldst * PAGE_BYTES) {
            fprintf(stderr, "mmap MAP_FIXED failed at entry %u (ldst=%u lsrc=%u): %s\n",
                    i, ldst, lsrc, strerror(errno));
            return -1;
        }
        count++;
        if (ad->hdr.mode == 1) {
            void *r2 = mmap(va + (size_t)lsrc * PAGE_BYTES, PAGE_BYTES, PROT_READ,
                            MAP_FIXED | MAP_SHARED, fd, (off_t)((size_t)ldst * PAGE_BYTES));
            if (r2 != va + (size_t)lsrc * PAGE_BYTES) {
                fprintf(stderr, "mmap MAP_FIXED swap failed at entry %u: %s\n", i, strerror(errno));
                return -1;
            }
            count++;
        }
    }
    if (applied_out) *applied_out = count;
    return 0;
}

static void apply_pte_memcpy(char *dst_buf, const char *base_buf, const PteAdapter *ad, uint32_t layer_slot, uint32_t pages_per_layer) {
    uint32_t lo = layer_slot * pages_per_layer;
    uint32_t hi = lo + pages_per_layer;
    for (uint32_t i = 0; i < ad->hdr.num_entries; i++) {
        uint32_t gdst = ad->entries[i].dst_page;
        uint32_t gsrc = ad->entries[i].src_page;
        if (gdst < lo || gdst >= hi) continue;
        uint32_t ldst = gdst - lo;
        uint32_t lsrc = gsrc - lo;
        memcpy(dst_buf + (size_t)ldst * PAGE_BYTES, base_buf + (size_t)lsrc * PAGE_BYTES, PAGE_BYTES);
        if (ad->hdr.mode == 1) {
            memcpy(dst_buf + (size_t)lsrc * PAGE_BYTES, base_buf + (size_t)ldst * PAGE_BYTES, PAGE_BYTES);
        }
    }
}

// Fast AVX2+FMA+OpenMP BF16 row-major GEMV: y[nr] = W_bf16[nr, nc] * x_f32[nc]
static void bf16_gemv_avx2(const uint16_t *W, const float *x, float *y, int nr, int nc) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const uint16_t *row = W + (size_t)r * nc;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 15 < nc; c += 16) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(row + c));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(row + c + 8));
            __m256i i0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16);
            __m256i i1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16);
            __m256 w0 = _mm256_castsi256_ps(i0);
            __m256 w1 = _mm256_castsi256_ps(i1);
            __m256 x0 = _mm256_loadu_ps(x + c);
            __m256 x1 = _mm256_loadu_ps(x + c + 8);
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
        for (; c < nc; c++) {
            uint32_t u = ((uint32_t)row[c]) << 16;
            float wf;
            memcpy(&wf, &u, sizeof(float));
            sum += wf * x[c];
        }
        y[r] = sum;
    }
}

typedef struct {
    long rss_kb;
    long pss_kb;
    long shared_clean_kb;
    long shared_dirty_kb;
    long private_clean_kb;
    long private_dirty_kb;
    long anon_kb;
} SmapsStats;

static SmapsStats read_smaps_rollup(pid_t pid) {
    char path[128];
    if (pid == 0) snprintf(path, sizeof(path), "/proc/self/smaps_rollup");
    else snprintf(path, sizeof(path), "/proc/%d/smaps_rollup", (int)pid);
    SmapsStats st = {0};
    FILE *f = fopen(path, "r");
    if (!f) return st;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        long val = 0;
        if (sscanf(line, "Rss: %ld kB", &val) == 1) st.rss_kb = val;
        else if (sscanf(line, "Pss: %ld kB", &val) == 1) st.pss_kb = val;
        else if (sscanf(line, "Shared_Clean: %ld kB", &val) == 1) st.shared_clean_kb = val;
        else if (sscanf(line, "Shared_Dirty: %ld kB", &val) == 1) st.shared_dirty_kb = val;
        else if (sscanf(line, "Private_Clean: %ld kB", &val) == 1) st.private_clean_kb = val;
        else if (sscanf(line, "Private_Dirty: %ld kB", &val) == 1) st.private_dirty_kb = val;
        else if (sscanf(line, "Anonymous: %ld kB", &val) == 1) st.anon_kb = val;
    }
    fclose(f);
    return st;
}

static int count_vmas(void) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int n = 0;
    char buf[512];
    while (fgets(buf, sizeof(buf), f)) n++;
    fclose(f);
    return n;
}

static void run_sha256sum(const char *path, char *out_hex, size_t out_sz) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "sha256sum \"%s\"", path);
    FILE *p = popen(cmd, "r");
    assert(p != NULL);
    if (fscanf(p, "%64s", out_hex) != 1) out_hex[0] = 0;
    pclose(p);
    (void)out_sz;
}

static void touch_all_pages(const char *va, size_t nbytes) {
    volatile uint64_t acc = 0;
    for (size_t off = 0; off < nbytes; off += PAGE_BYTES) {
        acc += (unsigned char)va[off];
    }
    (void)acc;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <backing_wg_bf16.bin | --synthetic> <adapter_a.pte> <adapter_b.pte> <layer_slot> [out_json]\n", argv[0]);
        return 1;
    }
    const char *backing_arg = argv[1];
    const char *path_a = argv[2];
    const char *path_b = argv[3];
    uint32_t layer_slot = (uint32_t)atoi(argv[4]);
    const char *out_json = (argc >= 6) ? argv[5] : NULL;

    assert(getpagesize() == (int)PAGE_BYTES);

    PteAdapter ad_a = load_pte(path_a);
    PteAdapter ad_b = load_pte(path_b);
    int nr = (int)ad_a.hdr.intermediate_size;
    int nc = (int)ad_a.hdr.hidden_size;
    size_t expected_bytes = (size_t)nr * nc * 2;

    char synth_path[] = "/tmp/pte_mmu_demo_synth_XXXXXX";
    int is_synthetic = (strcmp(backing_arg, "--synthetic") == 0);
    const char *backing_path = backing_arg;
    if (is_synthetic) {
        int sfd = mkstemp(synth_path);
        assert(sfd >= 0);
        uint16_t *row_buf = (uint16_t *)malloc(PAGE_BYTES);
        assert(row_buf != NULL);
        uint32_t seed = 0x1337C0DEu;
        size_t pages = expected_bytes / PAGE_BYTES;
        for (size_t p = 0; p < pages; p++) {
            for (size_t k = 0; k < PAGE_BYTES / 2; k++) {
                seed = seed * 1664525u + 1013904223u;
                // Valid small BF16 values in [-0.25, +0.25] (exponent 0x3C..0x3E)
                uint16_t sign = (uint16_t)((seed >> 31) << 15);
                uint16_t exp  = (uint16_t)((0x3Bu + ((seed >> 28) & 3u)) << 7);
                uint16_t mant = (uint16_t)((seed >> 16) & 0x7Fu);
                row_buf[k] = (uint16_t)(sign | exp | mant);
            }
            assert(write(sfd, row_buf, PAGE_BYTES) == (ssize_t)PAGE_BYTES);
        }
        free(row_buf);
        close(sfd);
        backing_path = synth_path;
    }

    struct stat st_file;
    assert(stat(backing_path, &st_file) == 0);
    size_t nbytes = (size_t)st_file.st_size;
    assert(nbytes % PAGE_BYTES == 0);
    assert(expected_bytes == nbytes);
    uint32_t pages_per_layer = (uint32_t)(nbytes / PAGE_BYTES);

    char sha_before[80] = {0}, sha_after[80] = {0};
    run_sha256sum(backing_path, sha_before, sizeof(sha_before));

    int fd = open(backing_path, O_RDONLY);
    assert(fd >= 0);

    // 1) Create THREE simultaneous MAP_SHARED read-only mappings of the EXACT same backing file!
    char *va_base = (char *)mmap(NULL, nbytes, PROT_READ, MAP_SHARED, fd, 0);
    char *va_a    = (char *)mmap(NULL, nbytes, PROT_READ, MAP_SHARED, fd, 0);
    char *va_b    = (char *)mmap(NULL, nbytes, PROT_READ, MAP_SHARED, fd, 0);
    assert(va_base != MAP_FAILED && va_a != MAP_FAILED && va_b != MAP_FAILED);

    int vmas_before = count_vmas();
    int remaps_a = 0, remaps_b = 0;

    double t0 = now_ms();
    assert(apply_pte_mmap(va_a, fd, &ad_a, layer_slot, pages_per_layer, &remaps_a) == 0);
    double setup_a_ms = now_ms() - t0;

    t0 = now_ms();
    assert(apply_pte_mmap(va_b, fd, &ad_b, layer_slot, pages_per_layer, &remaps_b) == 0);
    double setup_b_ms = now_ms() - t0;

    // Also measure live in-place hot-switch (restore Base -> attach B) on a 4th mapping
    char *va_hot = (char *)mmap(NULL, nbytes, PROT_READ, MAP_SHARED, fd, 0);
    assert(va_hot != MAP_FAILED);
    assert(apply_pte_mmap(va_hot, fd, &ad_a, layer_slot, pages_per_layer, NULL) == 0);
    double t_sw = now_ms();
    // Reset to Base in 1 mmap call, then attach Adapter B!
    assert(mmap(va_hot, nbytes, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 0) == va_hot);
    assert(apply_pte_mmap(va_hot, fd, &ad_b, layer_slot, pages_per_layer, NULL) == 0);
    double hot_switch_ms = now_ms() - t_sw;
    munmap(va_hot, nbytes);

    int vmas_after = count_vmas();

    // Touch all 3 mappings so all pages are resident
    touch_all_pages(va_base, nbytes);
    touch_all_pages(va_a, nbytes);
    touch_all_pages(va_b, nbytes);

    // 2) Verify 3-process physical page sharing (Base, Adapter A, Adapter B in 3 simultaneous OS processes!)
    // Before allocating explicit copies, measure clean 3-process smaps_rollup!
    int p_ready_a[2], p_ready_b[2], p_go[2];
    assert(pipe(p_ready_a) == 0 && pipe(p_ready_b) == 0 && pipe(p_go) == 0);

    pid_t pid_a = fork();
    if (pid_a == 0) {
        munmap(va_base, nbytes);
        munmap(va_b, nbytes);
        touch_all_pages(va_a, nbytes);
        char c = 1;
        assert(write(p_ready_a[1], &c, 1) == 1);
        assert(read(p_go[0], &c, 1) == 1);
        _exit(0);
    }
    pid_t pid_b = fork();
    if (pid_b == 0) {
        munmap(va_base, nbytes);
        munmap(va_a, nbytes);
        touch_all_pages(va_b, nbytes);
        char c = 1;
        assert(write(p_ready_b[1], &c, 1) == 1);
        assert(read(p_go[0], &c, 1) == 1);
        _exit(0);
    }
    char c_wait = 0;
    assert(read(p_ready_a[0], &c_wait, 1) == 1);
    assert(read(p_ready_b[0], &c_wait, 1) == 1);

    SmapsStats sm_parent = read_smaps_rollup(0);
    SmapsStats sm_proc_a = read_smaps_rollup(pid_a);
    SmapsStats sm_proc_b = read_smaps_rollup(pid_b);

    char go_bytes[2] = {1, 1};
    assert(write(p_go[1], go_bytes, 2) == 2);
    waitpid(pid_a, NULL, 0);
    waitpid(pid_b, NULL, 0);
    close(p_ready_a[0]); close(p_ready_a[1]);
    close(p_ready_b[0]); close(p_ready_b[1]);
    close(p_go[0]); close(p_go[1]);

    // 3) Explicit memcpy reference copies for Adapter A and Adapter B to prove 0 bitwise diff!
    char *copy_a = (char *)aligned_alloc(64, nbytes);
    char *copy_b = (char *)aligned_alloc(64, nbytes);
    assert(copy_a && copy_b);
    memcpy(copy_a, va_base, nbytes);
    memcpy(copy_b, va_base, nbytes);
    apply_pte_memcpy(copy_a, va_base, &ad_a, layer_slot, pages_per_layer);
    apply_pte_memcpy(copy_b, va_base, &ad_b, layer_slot, pages_per_layer);

    assert(memcmp(va_a, copy_a, nbytes) == 0);
    assert(memcmp(va_b, copy_b, nbytes) == 0);

    // Prepare deterministic input vector x
    float *x = (float *)aligned_alloc(64, (size_t)nc * sizeof(float));
    uint32_t rng = 1337u;
    for (int i = 0; i < nc; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((int)(rng >> 8)) * 0x1p-23f - 1.0f;
    }

    float *y_base   = (float *)aligned_alloc(64, (size_t)nr * sizeof(float));
    float *y_mmu_a  = (float *)aligned_alloc(64, (size_t)nr * sizeof(float));
    float *y_copy_a = (float *)aligned_alloc(64, (size_t)nr * sizeof(float));
    float *y_mmu_b  = (float *)aligned_alloc(64, (size_t)nr * sizeof(float));
    float *y_copy_b = (float *)aligned_alloc(64, (size_t)nr * sizeof(float));

    const uint16_t *ws[5] = {
        (const uint16_t *)va_base,
        (const uint16_t *)va_a,
        (const uint16_t *)copy_a,
        (const uint16_t *)va_b,
        (const uint16_t *)copy_b,
    };
    float *ys[5] = {y_base, y_mmu_a, y_copy_a, y_mmu_b, y_copy_b};

    // Spin up all OMP threads to steady-state EPYC clock before benchmarking
    for (int w = 0; w < 60; w++) {
        bf16_gemv_avx2(ws[0], x, ys[0], nr, nc);
    }
    // Fair isolated benchmark: each mapping is warmed up identically in L3 before 51 timed runs
    const int warmup = 25, iters = 51;
    double times[5][51];
    for (int k = 0; k < 5; k++) {
        for (int w = 0; w < warmup; w++) {
            bf16_gemv_avx2(ws[k], x, ys[k], nr, nc);
        }
        for (int j = 0; j < iters; j++) {
            double ts = now_ms();
            bf16_gemv_avx2(ws[k], x, ys[k], nr, nc);
            times[k][j] = now_ms() - ts;
        }
    }

    int diff_a_vs_copy = 0, diff_b_vs_copy = 0;
    int changed_a_vs_base = 0, changed_b_vs_base = 0, diff_a_vs_b = 0;
    for (int i = 0; i < nr; i++) {
        if (memcmp(&y_mmu_a[i], &y_copy_a[i], sizeof(float)) != 0) diff_a_vs_copy++;
        if (memcmp(&y_mmu_b[i], &y_copy_b[i], sizeof(float)) != 0) diff_b_vs_copy++;
        if (y_mmu_a[i] != y_base[i]) changed_a_vs_base++;
        if (y_mmu_b[i] != y_base[i]) changed_b_vs_base++;
        if (y_mmu_a[i] != y_mmu_b[i]) diff_a_vs_b++;
    }
    assert(diff_a_vs_copy == 0 && diff_b_vs_copy == 0);

    double med[5];
    for (int k = 0; k < 5; k++) {
        qsort(times[k], iters, sizeof(double), cmp_double);
        med[k] = times[k][iters / 2];
    }

    run_sha256sum(backing_path, sha_after, sizeof(sha_after));
    assert(strcmp(sha_before, sha_after) == 0);

    double ovh_a_pct = (med[1] - med[0]) / med[0] * 100.0;
    double ovh_b_pct = (med[3] - med[0]) / med[0] * 100.0;

    printf("=== PTE-TUNING Native Linux MMU Proof (AMD EPYC, OMP threads=%d) ===\n", omp_get_max_threads());
    printf("Backing file: %s (%zu bytes = %.2f MiB, %d x %d BF16, %u 4-KiB pages)\n",
           backing_path, nbytes, nbytes / (1024.0 * 1024.0), nr, nc, pages_per_layer);
    printf("SHA-256 before: %s\n", sha_before);
    printf("SHA-256 after : %s  [UNCHANGED: PASS]\n", sha_after);
    printf("Layer slot %u remaps: Adapter A = %d pages (%.4f ms), Adapter B = %d pages (%.4f ms)\n",
           layer_slot, remaps_a, setup_a_ms, remaps_b, setup_b_ms);
    printf("In-place hot-switch (Adapter A -> Base -> Adapter B): %.4f ms\n", hot_switch_ms);
    printf("Process VMAs (/proc/self/maps): before=%d, after=%d (+%d)\n",
           vmas_before, vmas_after, vmas_after - vmas_before);
    printf("\n--- Bitwise GEMV Verification (51-run median, AVX2+FMA BF16) ---\n");
    printf("Adapter A vs explicit memcpy copy: %d mismatches (PASS), %d/%d rows changed vs Base\n",
           diff_a_vs_copy, changed_a_vs_base, nr);
    printf("Adapter B vs explicit memcpy copy: %d mismatches (PASS), %d/%d rows changed vs Base\n",
           diff_b_vs_copy, changed_b_vs_base, nr);
    printf("Adapter A vs Adapter B distinct output rows: %d/%d\n", diff_a_vs_b, nr);
    printf("Median GEMV Base      : %.4f ms\n", med[0]);
    printf("Median GEMV MMU Adpt A: %.4f ms (%+.2f%% vs Base)\n", med[1], ovh_a_pct);
    printf("Median GEMV Copy AdptA: %.4f ms\n", med[2]);
    printf("Median GEMV MMU Adpt B: %.4f ms (%+.2f%% vs Base)\n", med[3], ovh_b_pct);
    printf("Median GEMV Copy AdptB: %.4f ms\n", med[4]);
    printf("\n--- 3 Simultaneous OS Processes Physical Memory Proof (smaps_rollup) ---\n");
    printf("Parent (3 mappings) : Rss=%ld kB, Pss=%ld kB, Shared_Clean=%ld kB, Private_Dirty=%ld kB\n",
           sm_parent.rss_kb, sm_parent.pss_kb, sm_parent.shared_clean_kb, sm_parent.private_dirty_kb);
    printf("Child A (Adapter A) : Rss=%ld kB, Pss=%ld kB, Shared_Clean=%ld kB, Private_Dirty=%ld kB\n",
           sm_proc_a.rss_kb, sm_proc_a.pss_kb, sm_proc_a.shared_clean_kb, sm_proc_a.private_dirty_kb);
    printf("Child B (Adapter B) : Rss=%ld kB, Pss=%ld kB, Shared_Clean=%ld kB, Private_Dirty=%ld kB\n",
           sm_proc_b.rss_kb, sm_proc_b.pss_kb, sm_proc_b.shared_clean_kb, sm_proc_b.private_dirty_kb);

    if (out_json) {
        FILE *jf = fopen(out_json, "w");
        assert(jf != NULL);
        fprintf(jf,
            "{\n"
            "  \"backing_file\": \"%s\",\n"
            "  \"backing_bytes\": %zu,\n"
            "  \"shape\": [%d, %d],\n"
            "  \"pages_per_layer\": %u,\n"
            "  \"layer_slot\": %u,\n"
            "  \"omp_threads\": %d,\n"
            "  \"sha256_before\": \"%s\",\n"
            "  \"sha256_after\": \"%s\",\n"
            "  \"sha256_unchanged\": true,\n"
            "  \"adapter_a_remaps_in_layer\": %d,\n"
            "  \"adapter_b_remaps_in_layer\": %d,\n"
            "  \"setup_a_ms\": %.4f,\n"
            "  \"setup_b_ms\": %.4f,\n"
            "  \"hot_switch_ms\": %.4f,\n"
            "  \"vmas_before\": %d,\n"
            "  \"vmas_after\": %d,\n"
            "  \"bitwise_mismatches_a\": %d,\n"
            "  \"bitwise_mismatches_b\": %d,\n"
            "  \"changed_rows_a_vs_base\": %d,\n"
            "  \"changed_rows_b_vs_base\": %d,\n"
            "  \"distinct_rows_a_vs_b\": %d,\n"
            "  \"gemv_median_ms\": {\n"
            "    \"base\": %.4f,\n"
            "    \"mmu_adapter_a\": %.4f,\n"
            "    \"copy_adapter_a\": %.4f,\n"
            "    \"mmu_adapter_b\": %.4f,\n"
            "    \"copy_adapter_b\": %.4f,\n"
            "    \"overhead_a_pct\": %.3f,\n"
            "    \"overhead_b_pct\": %.3f\n"
            "  },\n"
            "  \"smaps_3proc_kb\": {\n"
            "    \"parent_3maps\": {\"rss\": %ld, \"pss\": %ld, \"shared_clean\": %ld, \"private_dirty\": %ld},\n"
            "    \"child_a\": {\"rss\": %ld, \"pss\": %ld, \"shared_clean\": %ld, \"private_dirty\": %ld},\n"
            "    \"child_b\": {\"rss\": %ld, \"pss\": %ld, \"shared_clean\": %ld, \"private_dirty\": %ld}\n"
            "  }\n"
            "}\n",
            backing_path, nbytes, nr, nc, pages_per_layer, layer_slot, omp_get_max_threads(),
            sha_before, sha_after, remaps_a, remaps_b, setup_a_ms, setup_b_ms, hot_switch_ms,
            vmas_before, vmas_after, diff_a_vs_copy, diff_b_vs_copy,
            changed_a_vs_base, changed_b_vs_base, diff_a_vs_b,
            med[0], med[1], med[2], med[3], med[4], ovh_a_pct, ovh_b_pct,
            sm_parent.rss_kb, sm_parent.pss_kb, sm_parent.shared_clean_kb, sm_parent.private_dirty_kb,
            sm_proc_a.rss_kb, sm_proc_a.pss_kb, sm_proc_a.shared_clean_kb, sm_proc_a.private_dirty_kb,
            sm_proc_b.rss_kb, sm_proc_b.pss_kb, sm_proc_b.shared_clean_kb, sm_proc_b.private_dirty_kb
        );
        fclose(jf);
    }

    munmap(va_base, nbytes);
    munmap(va_a, nbytes);
    munmap(va_b, nbytes);
    close(fd);
    if (is_synthetic) unlink(synth_path);
    free(copy_a); free(copy_b);
    free(x); free(y_base); free(y_mmu_a); free(y_copy_a); free(y_mmu_b); free(y_copy_b);
    free(ad_a.entries); free(ad_b.entries);
    return 0;
}
