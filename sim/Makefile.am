# This file is part of SWIFT.
# Copyright (c) 2012 pedro.gonnet@durham.ac.uk
#               2015 schaller@strw.leidenuniv.nl
#               2025 mladen.ivkovic@durham.ac.uk
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# Automake stuff
ACLOCAL_AMFLAGS = -I m4

# Show the way...
SUBDIRS = src tests 

# Common flags
MYFLAGS = -DWITH_CUDA

# Add the source directory and the non-standard paths to the included library headers to CFLAGS
AM_CFLAGS = -I$(top_srcdir)/src -I$(top_srcdir)/src/swift_placeholders -I$(top_srcdir)/src/swift_placeholders/cuda $(CFLAGS)
AM_LDFLAGS = $(LDFLAGS)

# Extra libraries.
EXTRA_LIBS = $(NUMA_LIBS) $(PROFILER_LIBS) $(TCMALLOC_LIBS) $(JEMALLOC_LIBS) $(TBBMALLOC_LIBS) 

# Programs.
bin_PROGRAMS = swiftgpupack

# Sources for swift
swiftgpupack_SOURCES = swiftgpupacksim.c
swiftgpupack_CFLAGS = $(AM_CFLAGS) $(CUDA_CFLAGS) $(MYFLAGS)
swiftgpupack_LDADD =  src/libswiftgpupacksim.la $(AM_LDFLAGS) $(EXTRA_LIBS) $(CUDA_LDFLAGS) $(CUDA_LIBS)

# Non-standard files that should be part of the distribution.
# Synthetic kernel benchmark (configure --enable-synth); kernels are generated
# by synth/generate_synth_kernels.py at build time.
SYNTH_GENERATED = synth/synth_kernel_types.h synth/synth_kernel_table.c \
	synth/synth_kernels_float_wide.c synth/synth_kernels_float_compact.c \
	synth/synth_kernels_float_soa.c synth/synth_kernels_float_soastag.c \
	synth/synth_kernels_double_wide.c synth/synth_kernels_double_soastag.c \
	synth/synth_kernels_double_compact.c synth/synth_kernels_double_soa.c

if BUILD_SYNTH
bin_PROGRAMS += swiftgpupacksim_synth
swiftgpupacksim_synth_SOURCES = synth/synth_main.c
nodist_swiftgpupacksim_synth_SOURCES = $(SYNTH_GENERATED)
swiftgpupacksim_synth_CFLAGS = $(AM_CFLAGS) -I$(top_srcdir)/synth -I$(top_builddir)/synth $(CUDA_CFLAGS) $(MYFLAGS) $(SYNTH_LIKWID_CFLAGS)
swiftgpupacksim_synth_LDADD = src/libswiftgpupacksim.la $(AM_LDFLAGS) $(EXTRA_LIBS) $(CUDA_LDFLAGS) $(CUDA_LIBS) $(SYNTH_LIKWID_LIBS)
BUILT_SOURCES = $(SYNTH_GENERATED)
CLEANFILES = $(SYNTH_GENERATED) synth/generated.stamp

synth/generated.stamp: $(top_srcdir)/synth/generate_synth_kernels.py
	@mkdir -p synth
	cd synth && $(PYTHON3) $(abs_top_srcdir)/synth/generate_synth_kernels.py --outdir .
	touch $@

$(SYNTH_GENERATED): synth/generated.stamp
endif

EXTRA_DIST = synth/generate_synth_kernels.py synth/synth_main.c 
