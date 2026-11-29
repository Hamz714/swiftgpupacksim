/*******************************************************************************
 * This file is part of swiftgpupacksim.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 ******************************************************************************/

/**
 * @file synth/synth_main.c
 * @brief Synthetic pack/unpack kernels replayed on the logged events.
 *
 * Replays the logged pack/unpack events exactly like run_simulation.c (same
 * log reader, one OpenMP thread per logged thread with schedule(static, 1),
 * a barrier after every step, the first particle of the cell locked around
 * each operation, getticks() around the kernel only, ticks summed over all
 * threads and steps), but every pack event calls the synthetic pack kernel
 * of the configuration and every unpack event its unpack kernel. The logs
 * are read once; then each configuration (type, particle layout, buffer
 * layout, loop split, n) is replayed in a shuffled order and gives one CSV
 * row.
 *
 * Memory is set up like the real run: particle arrays posix_memalign'ed with
 * SWIFT_PART_ALIGNMENT and zeroed by the master thread; per thread and
 * subtype one send and one recv buffer of part_buffer_size = 1e6 particles,
 * pinned with cudaMallocHost (posix_memalign with NO_CUDA_MALLOCHOST); SoA
 * buffer field arrays allocated one by one and staggered by
 * GPU_BUFFER_SOA_STAGGER like the real SoA buffers. Particle layout "soa"
 * allocates its arrays like the soa realisation (posix_memalign per array, so
 * all arrays start at the same offset within a page); "soastag" shifts array
 * j by j * GPU_BUFFER_SOA_STAGGER to separate cache-set conflicts from data
 * volume.
 *
 * --check replays a prefix of step 0 serially with deterministic particle and
 * buffer data and compares, after every event, the buffer (pack) or the
 * particles (unpack) with a plain reference computed field by field, and
 * that nothing outside the moved fields / the event's range changed.
 */

#include "../config.h"

#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef NO_CUDA_MALLOCHOST
#include <cuda_runtime.h>
#endif

#include "io.h"
#include "packing_data_struct.h"
#include "parameters.h"
#include "swift_placeholders/atomic.h"
#include "swift_placeholders/clocks.h"
#include "swift_placeholders/cuda/gpu_part_structs.h"
#include "swift_placeholders/cycle.h"
#include "swift_placeholders/error.h"
#include "swift_placeholders/memuse.h"
#include "swift_placeholders/task.h"
#include "swift_placeholders/timers.h"
#include "synth_kernel_types.h"

/* LIKWID marker regions around the replay of each configuration, only with
 * configure --with-synth-likwid=<prefix> (defines SYNTH_LIKWID and
 * LIKWID_PERFMON); without it the macros below do nothing. */
#ifdef SYNTH_LIKWID
#include <likwid-marker.h>
#else
#define LIKWID_MARKER_INIT
#define LIKWID_MARKER_THREADINIT
#define LIKWID_MARKER_REGISTER(name)
#define LIKWID_MARKER_START(name)
#define LIKWID_MARKER_STOP(name)
#define LIKWID_MARKER_CLOSE
#endif

/*! Empty kernel: replays the events with the same locks, timers and calls
 * but moves no data (counter baseline). Selected by a configuration line
 * starting with "null". */
static void synth_null_kernel(const ptrdiff_t first, const int count,
                              const struct synth_buffer* buffer,
                              const int pack_index) {}
static const struct synth_kernel_entry synth_null_entry = {
    "null", "null", "null", "null", 0, 4, 0, NULL, synth_null_kernel,
    synth_null_kernel};

#define SYNTH_PART_BUFFER_SIZE 1000000
/* SoA field arrays 0..19 can hold doubles, 20..39 only floats */
#define SYNTH_SOA_ELEM_SIZE(j) ((j) < SYNTH_NMAX_DOUBLE ? 8 : 4)

char* synth_parts_wide;
char* synth_parts_compact;
char* synth_parts_soa[SYNTH_NMAX];
char* synth_parts_soastag[SYNTH_NMAX];

struct synth_options {
  char configs_file[512];
  char out_file[512];
  unsigned long long seed;
  int check;
  int check_events;
  int warmup;
  int resume;
  /*! 0 both, 1 pack only, 2 unpack only (other direction: empty kernel) */
  int direction;
};

/* ------------------------------------------------------------------------ */
/* helpers                                                                    */
/* ------------------------------------------------------------------------ */

static unsigned long long splitmix64(unsigned long long* s) {
  unsigned long long z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static void* synth_pinned_alloc(size_t bytes) {
  void* p = NULL;
#ifdef NO_CUDA_MALLOCHOST
  if (swift_memalign("synth_buffer", &p, SWIFT_PART_ALIGNMENT, bytes) != 0)
    error("Failed to allocate %zu bytes for a synthetic buffer", bytes);
#else
  cudaError_t cu_error = cudaMallocHost(&p, bytes);
  if (cu_error != cudaSuccess)
    error("cudaMallocHost of %zu bytes failed: %s", bytes,
          cudaGetErrorString(cu_error));
#endif
  return p;
}

static void synth_pinned_free(void* p) {
#ifdef NO_CUDA_MALLOCHOST
  free(p);
#else
  cudaFreeHost(p);
#endif
}

static void synth_buffer_alloc(struct synth_buffer* b) {
  b->aos = synth_pinned_alloc((size_t)SYNTH_PART_BUFFER_SIZE * SYNTH_PART_BYTES);
  for (int j = 0; j < SYNTH_NMAX; j++) {
    const size_t off = (size_t)j * GPU_BUFFER_SOA_STAGGER;
    char* base = synth_pinned_alloc(
        (size_t)SYNTH_PART_BUFFER_SIZE * SYNTH_SOA_ELEM_SIZE(j) + off);
    b->soa[j] = base + off;
  }
}

static void synth_buffer_free(struct synth_buffer* b) {
  synth_pinned_free(b->aos);
  for (int j = 0; j < SYNTH_NMAX; j++)
    synth_pinned_free(b->soa[j] - (size_t)j * GPU_BUFFER_SOA_STAGGER);
}

/*! timer index of an event (same timers as the real replay) */
static int synth_timer(enum task_types type, enum task_subtypes subtype) {
  const int pack = (type == task_type_pack);
  if (subtype == task_subtype_density)
    return pack ? timer_density_pack : timer_density_unpack;
  if (subtype == task_subtype_gradient)
    return pack ? timer_gradient_pack : timer_gradient_unpack;
  if (subtype == task_subtype_force)
    return pack ? timer_force_pack : timer_force_unpack;
  error("Unknown task subtype %d", subtype);
  return 0;
}

static int synth_subtype_index(enum task_subtypes subtype) {
  if (subtype == task_subtype_density) return 0;
  if (subtype == task_subtype_gradient) return 1;
  if (subtype == task_subtype_force) return 2;
  error("Unknown task subtype %d", subtype);
  return 0;
}

/* ------------------------------------------------------------------------ */
/* configuration list                                                         */
/* ------------------------------------------------------------------------ */

static int synth_match(const char* pattern, const char* value) {
  return strcmp(pattern, "*") == 0 || strcmp(pattern, value) == 0;
}

/*! n list like "1-40" or "1,2,15-17,31-33" or "*" */
static int synth_n_in_list(const char* list, int n) {
  if (strcmp(list, "*") == 0) return 1;
  char buf[512];
  strncpy(buf, list, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = 0;
  for (char* tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
    int a, b;
    if (sscanf(tok, "%d-%d", &a, &b) == 2) {
      if (n >= a && n <= b) return 1;
    } else if (sscanf(tok, "%d", &a) == 1) {
      if (n == a) return 1;
    }
  }
  return 0;
}

/**
 * Select kernels from a file with lines "type layout buffer split nlist"
 * ('*' = all; '#' comments). Without a file, all kernels are selected.
 */
static const struct synth_kernel_entry** synth_select(const char* fname,
                                                      int* n_sel) {
  int n_all = 0;
  for (int t = 0; t < synth_kernel_n_tables; t++)
    n_all += *synth_kernel_table_sizes[t];
  const struct synth_kernel_entry** sel =
      malloc((n_all + 1) * sizeof(struct synth_kernel_entry*));
  char lines[256][5][512];
  int n_lines = 0;
  if (fname[0]) {
    FILE* fp = fopen(fname, "r");
    if (fp == NULL) error("Cannot open configuration file %s", fname);
    char line[2048];
    while (fgets(line, sizeof(line), fp)) {
      char* hash = strchr(line, '#');
      if (hash) *hash = 0;
      char a[5][512];
      if (sscanf(line, "%511s %511s %511s %511s %511s", a[0], a[1], a[2], a[3],
                 a[4]) != 5)
        continue;
      if (n_lines == 256) error("Too many lines in %s", fname);
      memcpy(lines[n_lines++], a, sizeof(a));
    }
    fclose(fp);
  }
  *n_sel = 0;
  for (int l = 0; l < n_lines; l++) {
    if (strcmp(lines[l][0], "null") == 0) {
      sel[(*n_sel)++] = &synth_null_entry;
      break;
    }
  }
  for (int t = 0; t < synth_kernel_n_tables; t++) {
    for (int k = 0; k < *synth_kernel_table_sizes[t]; k++) {
      const struct synth_kernel_entry* e = &synth_kernel_tables[t][k];
      int take = (n_lines == 0);
      for (int l = 0; l < n_lines && !take; l++)
        take = synth_match(lines[l][0], e->type) &&
               synth_match(lines[l][1], e->layout) &&
               synth_match(lines[l][2], e->buffer) &&
               synth_match(lines[l][3], e->split) &&
               synth_n_in_list(lines[l][4], e->n);
      if (take) sel[(*n_sel)++] = e;
    }
  }
  return sel;
}

/* ------------------------------------------------------------------------ */
/* particle and buffer data                                                   */
/* ------------------------------------------------------------------------ */

static void synth_alloc_particles(size_t nr_parts) {
  /* Like init_part_arrays() of the realisations: memalign + memset by the
   * calling (master) thread. */
  if (swift_memalign("synth_parts_wide", (void**)&synth_parts_wide,
                     SWIFT_PART_ALIGNMENT, nr_parts * SYNTH_PART_BYTES) != 0)
    error("Failed to allocate wide particles");
  memset(synth_parts_wide, 0, nr_parts * SYNTH_PART_BYTES);
  if (swift_memalign("synth_parts_compact", (void**)&synth_parts_compact,
                     SWIFT_PART_ALIGNMENT, nr_parts * SYNTH_PART_BYTES) != 0)
    error("Failed to allocate compact particles");
  memset(synth_parts_compact, 0, nr_parts * SYNTH_PART_BYTES);
  for (int j = 0; j < SYNTH_NMAX; j++) {
    const size_t bytes = nr_parts * SYNTH_SOA_ELEM_SIZE(j);
    if (swift_memalign("synth_parts_soa", (void**)&synth_parts_soa[j],
                       SWIFT_PART_ALIGNMENT, bytes) != 0)
      error("Failed to allocate soa particle array %d", j);
    memset(synth_parts_soa[j], 0, bytes);
    /* soastag: same allocation, array j shifted by j * GPU_BUFFER_SOA_STAGGER
     * (like the SoA transfer buffers) */
    const size_t off = (size_t)j * GPU_BUFFER_SOA_STAGGER;
    char* base = NULL;
    if (swift_memalign("synth_parts_soastag", (void**)&base,
                       SWIFT_PART_ALIGNMENT, bytes + off) != 0)
      error("Failed to allocate soastag particle array %d", j);
    memset(base, 0, bytes + off);
    synth_parts_soastag[j] = base + off;
  }
  message("Synthetic particles: %zu x (wide %d B + compact %d B + 2 x soa %d B)",
          nr_parts, SYNTH_PART_BYTES, SYNTH_PART_BYTES,
          SYNTH_NMAX_DOUBLE * 8 + (SYNTH_NMAX - SYNTH_NMAX_DOUBLE) * 4);
  /* page offsets of the first soa / soastag arrays (cache-set placement) */
  message("soa array offsets mod 4096: %lu %lu %lu; soastag: %lu %lu %lu",
          (unsigned long)((uintptr_t)synth_parts_soa[0] % 4096),
          (unsigned long)((uintptr_t)synth_parts_soa[1] % 4096),
          (unsigned long)((uintptr_t)synth_parts_soa[2] % 4096),
          (unsigned long)((uintptr_t)synth_parts_soastag[0] % 4096),
          (unsigned long)((uintptr_t)synth_parts_soastag[1] % 4096),
          (unsigned long)((uintptr_t)synth_parts_soastag[2] % 4096));
}

/*! address of field j of particle i in the configuration's particle layout */
static char* synth_part_addr(const struct synth_kernel_entry* e, size_t i,
                             int j) {
  const size_t es = e->elem_size;
  if (strcmp(e->layout, "wide") == 0)
    return synth_parts_wide + i * SYNTH_PART_BYTES + j * es;
  if (strcmp(e->layout, "compact") == 0)
    return synth_parts_compact + (i * e->n + j) * es;
  if (strcmp(e->layout, "soa") == 0) return synth_parts_soa[j] + i * es;
  return synth_parts_soastag[j] + i * es;
}

/*! address of field j of buffer slot i in the configuration's buffer layout */
static char* synth_buf_addr(const struct synth_kernel_entry* e,
                            const struct synth_buffer* b, size_t i, int j) {
  const size_t es = e->elem_size;
  if (strcmp(e->buffer, "aos") == 0) return b->aos + (i * e->n + j) * es;
  return b->soa[j] + i * es;
}

/*! deterministic, exactly representable, mostly distinct values */
static void synth_store_value(char* dst, int elem_size, size_t key) {
  const double v = (double)(key % 1048573) * 0.25 + 1.0;
  if (elem_size == 4) {
    const float f = (float)v;
    memcpy(dst, &f, 4);
  } else {
    memcpy(dst, &v, 8);
  }
}

/* ------------------------------------------------------------------------ */
/* correctness check                                                          */
/* ------------------------------------------------------------------------ */

#define SYNTH_CHECK_MARGIN 4

struct synth_check_counts {
  long long events;
  long long failures;
};

static void synth_check_event(const struct synth_kernel_entry* e,
                              const struct packing_data* ev,
                              const struct synth_buffer* b,
                              struct synth_check_counts* cnt,
                              size_t nr_parts) {
  const int pack = (ev->task_type == task_type_pack);
  const int es = e->elem_size;
  const int nmax = (es == 4) ? SYNTH_NMAX_FLOAT : SYNTH_NMAX_DOUBLE;
  const int n = e->n;
  const int count = ev->count;
  const size_t first = ev->part_offset;
  /* particle range incl. margin, and the fields that exist in this layout */
  const size_t p_lo = first >= SYNTH_CHECK_MARGIN ? first - SYNTH_CHECK_MARGIN : 0;
  size_t p_hi = first + count + SYNTH_CHECK_MARGIN;
  if (p_hi > nr_parts) p_hi = nr_parts;
  const int nf_part = strcmp(e->layout, "wide") == 0 ? nmax : n;
  const size_t b_lo = ev->pack_index >= SYNTH_CHECK_MARGIN
                          ? ev->pack_index - SYNTH_CHECK_MARGIN
                          : 0;
  const size_t b_hi = ev->pack_index + count + SYNTH_CHECK_MARGIN;

  /* snapshots */
  const size_t np = p_hi - p_lo, nb = b_hi - b_lo;
  char* ps = malloc(np * nf_part * es);
  char* bs = malloc(nb * n * es);
  for (size_t i = 0; i < np; i++)
    for (int j = 0; j < nf_part; j++)
      memcpy(ps + (i * nf_part + j) * es, synth_part_addr(e, p_lo + i, j), es);
  for (size_t i = 0; i < nb; i++)
    for (int j = 0; j < n; j++)
      memcpy(bs + (i * n + j) * es, synth_buf_addr(e, b, b_lo + i, j), es);

  /* the kernel under test */
  if (pack)
    e->pack(ev->part_offset, count, b, ev->pack_index);
  else
    e->unpack(ev->part_offset, count, b, ev->pack_index);

  int bad = 0;
  /* particles */
  for (size_t i = 0; i < np && !bad; i++) {
    const size_t pi = p_lo + i;
    const int inside = pi >= first && pi < first + count;
    for (int j = 0; j < nf_part && !bad; j++) {
      char expect[8];
      memcpy(expect, ps + (i * nf_part + j) * es, es);
      if (!pack && inside && j < n) {
        const size_t bi = ev->pack_index + (pi - first);
        const char* bv = bs + ((bi - b_lo) * n + j) * es;
        if (es == 4) {
          float x, y;
          memcpy(&x, expect, 4);
          memcpy(&y, bv, 4);
          x = x + y;
          memcpy(expect, &x, 4);
        } else {
          double x, y;
          memcpy(&x, expect, 8);
          memcpy(&y, bv, 8);
          x = x + y;
          memcpy(expect, &x, 8);
        }
      }
      if (memcmp(expect, synth_part_addr(e, pi, j), es) != 0) bad = 1;
    }
  }
  /* buffer */
  for (size_t i = 0; i < nb && !bad; i++) {
    const size_t bi = b_lo + i;
    const int inside = bi >= (size_t)ev->pack_index &&
                       bi < (size_t)ev->pack_index + count;
    for (int j = 0; j < n && !bad; j++) {
      const char* expect = bs + (i * n + j) * es;
      if (pack && inside) {
        const size_t pi = first + (bi - ev->pack_index);
        expect = ps + ((pi - p_lo) * nf_part + j) * es;
      }
      if (memcmp(expect, synth_buf_addr(e, b, bi, j), es) != 0) bad = 1;
    }
  }
  free(ps);
  free(bs);
  cnt->events++;
  cnt->failures += bad;
}

/*! deterministic particle data and recv/send buffer contents for --check */
static void synth_check_init(const struct synth_kernel_entry* e,
                             size_t nr_parts, struct synth_buffer* bufs,
                             int n_bufs, size_t buf_len) {
  const int es = e->elem_size;
  const int nmax = (es == 4) ? SYNTH_NMAX_FLOAT : SYNTH_NMAX_DOUBLE;
  const int nf = strcmp(e->layout, "wide") == 0 ? nmax : e->n;
  for (size_t i = 0; i < nr_parts; i++)
    for (int j = 0; j < nf; j++)
      synth_store_value(synth_part_addr(e, i, j), es, i * 64 + j);
  for (int k = 0; k < n_bufs; k++)
    for (size_t i = 0; i < buf_len; i++)
      for (int j = 0; j < e->n; j++)
        synth_store_value(synth_buf_addr(e, &bufs[k], i, j), es,
                          (k + 1) * 7919 + i * 64 + j + 33);
}

/* ------------------------------------------------------------------------ */
/* main                                                                       */
/* ------------------------------------------------------------------------ */

static void synth_usage(void) {
  printf(
      "swiftgpupacksim_synth [options] [-s steps] --noflush <data dir>\n"
      "  --configs <file>   lines 'type layout buffer split nlist' ('*' = all,\n"
      "                     nlist e.g. 1-40 or 1,15-17); default: all kernels\n"
      "  --out <file>       CSV output (default synth_results.csv)\n"
      "  --seed <int>       seed of the shuffled run order (default 20261128)\n"
      "  --warmup <int>     warm-up replays before the measured ones (default 1)\n"
      "  --direction <d>    pack, unpack or both (default): with pack (unpack) the\n"
      "                     unpack (pack) events call an empty kernel (counters\n"
      "                     of one direction only)\n"
      "  --resume           if --out exists (same seed), append and skip the\n"
      "                     configurations already in it\n"
      "  --check            correctness check instead of timing\n"
      "  --check-events <N> events per logged thread checked (step 0, default 500)\n"
      "  -v, -s, --noflush and the data directory as for swiftgpupack\n");
}

int main(int argc, char* argv[]) {

  struct synth_options opt;
  memset(&opt, 0, sizeof(opt));
  strcpy(opt.out_file, "synth_results.csv");
  opt.seed = 20261128ULL;
  opt.check_events = 500;
  opt.warmup = 1;

  /* Our own flags; everything else goes to the mini-app's parser */
  char** argv2 = malloc(argc * sizeof(char*));
  int argc2 = 0;
  argv2[argc2++] = argv[0];
  for (int i = 1; i < argc; i++) {
    const int has_next = i + 1 < argc;
    if (strcmp(argv[i], "--configs") == 0 && has_next) {
      strncpy(opt.configs_file, argv[++i], sizeof(opt.configs_file) - 1);
    } else if (strcmp(argv[i], "--out") == 0 && has_next) {
      strncpy(opt.out_file, argv[++i], sizeof(opt.out_file) - 1);
    } else if (strcmp(argv[i], "--seed") == 0 && has_next) {
      opt.seed = strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--warmup") == 0 && has_next) {
      opt.warmup = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--direction") == 0 && has_next) {
      i++;
      if (strcmp(argv[i], "pack") == 0)
        opt.direction = 1;
      else if (strcmp(argv[i], "unpack") == 0)
        opt.direction = 2;
      else if (strcmp(argv[i], "both") != 0)
        error("--direction must be pack, unpack or both");
    } else if (strcmp(argv[i], "--resume") == 0) {
      opt.resume = 1;
    } else if (strcmp(argv[i], "--check") == 0) {
      opt.check = 1;
    } else if (strcmp(argv[i], "--check-events") == 0 && has_next) {
      opt.check_events = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      synth_usage();
      return 0;
    } else {
      argv2[argc2++] = argv[i];
    }
  }

  struct parameters params;
  init_params(&params);
  io_parse_cmdlineargs(argc2, argv2, &params);
  validate_cmdline_params(&params);
  if (!params.no_cache_flush)
    error("swiftgpupacksim_synth only supports --noflush (no cache flushing)");
  clocks_set_cpufreq(0);
  io_read_logged_params(&params);
  print_params(&params);

  /* Kernels to run, in a shuffled order */
  int n_sel = 0;
  const struct synth_kernel_entry** sel = synth_select(opt.configs_file, &n_sel);
  if (n_sel == 0) error("No configuration selected");
  unsigned long long rng = opt.seed;
  for (int i = n_sel - 1; i > 0; i--) {
    const int j = (int)(splitmix64(&rng) % (unsigned long long)(i + 1));
    const struct synth_kernel_entry* tmp = sel[i];
    sel[i] = sel[j];
    sel[j] = tmp;
  }
  message("%d configurations selected, seed %llu", n_sel, opt.seed);

  /* Read all logged events once (like the real replay, one OpenMP thread per
   * logged thread) */
  const int nr_threads = params.nr_threads;
  const int nr_steps = opt.check ? 1 : params.nr_steps;
  const int n_omp = opt.check ? 1 : nr_threads;
  struct packing_data** events =
      malloc((size_t)nr_steps * nr_threads * sizeof(struct packing_data*));
  int* n_events = malloc((size_t)nr_steps * nr_threads * sizeof(int));
  const ticks tic_read = getticks();
#pragma omp parallel for schedule(static, 1) num_threads(nr_threads)
  for (int k = 0; k < nr_steps * nr_threads; k++) {
    const int step = k / nr_threads, thread_id = k % nr_threads;
    char logfile[IO_MAX_FILENAME_SIZE];
    io_util_construct_log_filename(logfile, thread_id, step, &params);
    events[k] = NULL;
    io_read_logged_events_file(logfile, &events[k], &n_events[k], &params);
  }
  long long n_ev_total = 0, n_part_total = 0;
  int max_buf_index = 0;
  for (int k = 0; k < nr_steps * nr_threads; k++) {
    if (opt.check && n_events[k] > opt.check_events)
      n_events[k] = opt.check_events;
    for (int i = 0; i < n_events[k]; i++) {
      const struct packing_data* ev = &events[k][i];
      n_ev_total++;
      n_part_total += ev->count;
      if (ev->pack_index + ev->count > max_buf_index)
        max_buf_index = ev->pack_index + ev->count;
      if ((size_t)ev->part_offset + ev->count > params.nr_parts)
        error("Event beyond the particle array");
    }
  }
  if (max_buf_index > SYNTH_PART_BUFFER_SIZE)
    error("Buffer index %d beyond the buffer size", max_buf_index);
  message("Read %lld events (%lld particles) in %.1f s; largest buffer index %d",
          n_ev_total, n_part_total,
          clocks_diff_ticks(getticks(), tic_read) / 1000., max_buf_index);

  synth_alloc_particles(params.nr_parts);

  omp_lock_t* part_locks = malloc(params.nr_parts * sizeof(omp_lock_t));
  for (size_t i = 0; i < params.nr_parts; i++) omp_init_lock(&part_locks[i]);

  /* --resume: configurations already in the output file are skipped; the
   * shuffled order (same seed) and run_order indices stay the same. */
  char* done = calloc(n_sel, 1);
  int n_done = 0;
  FILE* old = opt.resume ? fopen(opt.out_file, "r") : NULL;
  if (old != NULL) {
    char line[1024];
    unsigned long long old_seed = 0;
    int have_seed = 0;
    while (fgets(line, sizeof(line), old)) {
      if (sscanf(line, "# seed: %llu", &old_seed) == 1) have_seed = 1;
      if (line[0] == '#' || strncmp(line, "run_order", 9) == 0) continue;
      int ro, n, es, nl;
      char ty[16], la[16], bu[16], sp[16];
      if (sscanf(line, "%d,%15[^,],%15[^,],%15[^,],%15[^,],%d,%d,%d", &ro, ty, la,
                 bu, sp, &n, &es, &nl) != 8)
        continue;
      if (ro < 0 || ro >= n_sel || strcmp(sel[ro]->type, ty) ||
          strcmp(sel[ro]->layout, la) || strcmp(sel[ro]->buffer, bu) ||
          strcmp(sel[ro]->split, sp) || sel[ro]->n != n)
        error("Row '%s' of %s does not match the configuration list/seed", line,
              opt.out_file);
      if (!done[ro]) n_done++;
      done[ro] = 1;
    }
    fclose(old);
    if (!have_seed || old_seed != opt.seed)
      error("%s was written with another seed", opt.out_file);
    message("Resuming: %d of %d configurations already in %s", n_done, n_sel,
            opt.out_file);
  }
  int first_todo = 0;
  while (first_todo < n_sel && done[first_todo]) first_todo++;
  if (first_todo == n_sel) {
    message("All %d configurations already done", n_sel);
    return 0;
  }

  FILE* out = fopen(opt.out_file, n_done > 0 ? "a" : "w");
  if (out == NULL) error("Cannot open %s", opt.out_file);
  if (n_done > 0) {
    fprintf(out, "# resumed with %d of %d configurations done\n", n_done, n_sel);
  } else {
  fprintf(out, "# swiftgpupacksim_synth\n# data: %s\n", params.data_root_dir);
  fprintf(out, "# nr_threads: %d\n# nr_steps: %d\n# nr_parts: %zu\n", nr_threads,
          nr_steps, params.nr_parts);
  fprintf(out, "# seed: %llu\n# configurations: %d\n# warmup: %d\n", opt.seed,
          n_sel, opt.warmup);
  fprintf(out, "# direction: %s\n",
          opt.direction == 1 ? "pack" : (opt.direction == 2 ? "unpack" : "both"));
  fprintf(out, "# soa buffer stagger: %d B\n# mode: %s\n",
          (int)GPU_BUFFER_SOA_STAGGER, opt.check ? "check" : "timing");
  fprintf(out, "# events: %lld\n# event particles: %lld\n", n_ev_total,
          n_part_total);
  if (opt.check)
    fprintf(out, "run_order,type,layout,buffer,split,n,elem_size,n_loops,"
                 "same_as,events_checked,failures\n");
  else
    fprintf(out, "run_order,type,layout,buffer,split,n,elem_size,n_loops,"
                 "same_as,pack_ms,unpack_ms,pack_d_ms,pack_g_ms,pack_f_ms,"
                 "unpack_d_ms,unpack_g_ms,unpack_f_ms,checksum\n");
  }

  ticks synth_timers[timer_count];
  double checksum = 0.;
  long long check_fail_total = 0, check_events_total = 0;
  int check_bad_configs = 0;
  struct synth_buffer* all_bufs =
      malloc((size_t)n_omp * 6 * sizeof(struct synth_buffer));
  const ticks tic_all = getticks();

  LIKWID_MARKER_INIT;
#pragma omp parallel num_threads(n_omp)
  {
    const int tid = omp_get_thread_num();
    LIKWID_MARKER_THREADINIT;
    /* 3 subtypes x (send, recv), allocated by the thread that uses them */
    struct synth_buffer* bufs = &all_bufs[tid * 6];
    for (int k = 0; k < 6; k++) synth_buffer_alloc(&bufs[k]);
    /* one marker region per configuration, named cfg<run_order> */
    char region[32];
    for (int c = 0; c < n_sel; c++) {
      snprintf(region, sizeof(region), "cfg%04d", c);
      LIKWID_MARKER_REGISTER(region);
    }
#pragma omp barrier

    for (int c = -opt.warmup; c < n_sel; c++) {
      if (c >= 0 && done[c]) continue; /* same decision on every thread */
      const struct synth_kernel_entry* e = sel[c < 0 ? first_todo : c];
      struct synth_check_counts cnt = {0, 0};

#pragma omp master
      {
        for (int t = 0; t < timer_count; t++) synth_timers[t] = 0;
        checksum = 0.;
        if (opt.check)
          synth_check_init(e, params.nr_parts, bufs, 6, (size_t)max_buf_index);
      }
#pragma omp barrier

      if (c >= 0) {
        snprintf(region, sizeof(region), "cfg%04d", c);
        LIKWID_MARKER_START(region);
      }
      for (int step = 0; step < nr_steps; step++) {
#pragma omp for schedule(static, 1)
        for (int thread_id = 0; thread_id < nr_threads; thread_id++) {
          const int k = step * nr_threads + thread_id;
          for (int i = 0; i < n_events[k]; i++) {
            const struct packing_data* ev = &events[k][i];
            const int pack = (ev->task_type == task_type_pack);
            const int sub = synth_subtype_index(ev->task_subtype);
            const struct synth_buffer* b = &bufs[2 * sub + (pack ? 0 : 1)];

            omp_set_lock(&part_locks[ev->part_offset]);
            if (opt.check) {
              synth_check_event(e, ev, b, &cnt, params.nr_parts);
            } else {
              const synth_kernel_fn fn =
                  pack ? (opt.direction == 2 ? synth_null_kernel : e->pack)
                       : (opt.direction == 1 ? synth_null_kernel : e->unpack);
              const ticks tic = getticks();
              fn(ev->part_offset, ev->count, b, ev->pack_index);
              const ticks toc = getticks();
              atomic_add(&synth_timers[synth_timer(ev->task_type, ev->task_subtype)],
                         toc - tic);
            }
            omp_unset_lock(&part_locks[ev->part_offset]);
          }
          /* Read back data written by this thread's last events so the
           * stores cannot be removed. */
          if (n_events[k] > 0) {
            const struct packing_data* ev = &events[k][n_events[k] - 1];
            const int pack = (ev->task_type == task_type_pack);
            const int sub = synth_subtype_index(ev->task_subtype);
            const struct synth_buffer* b = &bufs[2 * sub + (pack ? 0 : 1)];
            double s = 0.;
            for (int j = 0; j < e->n; j++) {
              double v = 0.;
              if (e->elem_size == 4) {
                float f;
                memcpy(&f, pack ? synth_buf_addr(e, b, ev->pack_index, j)
                                : synth_part_addr(e, ev->part_offset, j), 4);
                v = f;
              } else {
                memcpy(&v, pack ? synth_buf_addr(e, b, ev->pack_index, j)
                                : synth_part_addr(e, ev->part_offset, j), 8);
              }
              s += v;
            }
#pragma omp atomic
            checksum += s;
          }
        }
        /* implicit barrier of the omp for = end of step, like the real run */
      }
      if (c >= 0) LIKWID_MARKER_STOP(region);

      if (opt.check) {
#pragma omp critical
        {
          check_events_total += cnt.events;
          check_fail_total += cnt.failures;
        }
      }
#pragma omp barrier
#pragma omp master
      {
        if (c >= 0) {
          fprintf(out, "%d,%s,%s,%s,%s,%d,%d,%d,%s,", c, e->type, e->layout,
                  e->buffer, e->split, e->n, e->elem_size, e->n_loops,
                  e->same_as ? e->same_as : "");
          if (opt.check) {
            fprintf(out, "%lld,%lld\n", cnt.events, cnt.failures);
            if (cnt.failures) check_bad_configs++;
          } else {
            const double pd = clocks_from_ticks(synth_timers[timer_density_pack]);
            const double pg = clocks_from_ticks(synth_timers[timer_gradient_pack]);
            const double pf = clocks_from_ticks(synth_timers[timer_force_pack]);
            const double ud = clocks_from_ticks(synth_timers[timer_density_unpack]);
            const double ug = clocks_from_ticks(synth_timers[timer_gradient_unpack]);
            const double uf = clocks_from_ticks(synth_timers[timer_force_unpack]);
            fprintf(out, "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%g\n",
                    pd + pg + pf, ud + ug + uf, pd, pg, pf, ud, ug, uf,
                    checksum);
          }
          fflush(out);
          if (params.verbose || (c + 1) % 50 == 0 || c + 1 == n_sel)
            message("%d/%d configurations done (%.1f s)", c + 1, n_sel,
                    clocks_diff_ticks(getticks(), tic_all) / 1000.);
        }
      }
#pragma omp barrier
    }

    for (int k = 0; k < 6; k++) synth_buffer_free(&bufs[k]);
  }
  LIKWID_MARKER_CLOSE;

  fclose(out);
  if (opt.check) {
    message("CHECK: %d configurations, %lld events checked, %lld failed "
            "events, %d configurations with failures",
            n_sel, check_events_total, check_fail_total, check_bad_configs);
  }
  message("Written %s", opt.out_file);
  return (opt.check && check_fail_total) ? 1 : 0;
}
