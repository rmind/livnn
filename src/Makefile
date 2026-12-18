#
# This file is in the public domain.
#

PROJ=		livnn
LIB=		lib$(PROJ)

SYSNAME:=	$(shell uname -s)

ifeq ($(DEBUG),1)
DEBUG=		1
endif
ifeq ($(MAKECMDGOALS),tests)
DEBUG=		1
endif
ifeq ($(MAKECMDGOALS),debug)
DEBUG=		1
endif

ifeq ($(MAKECMDGOALS),coverage)
CFLAGS+=	--coverage
LDFLAGS+=	--coverage
DEBUG=		1
endif

#
# Common C compiler flags.
#
CFLAGS+=	-std=gnu2x -O3 -g -Wall -Wextra -Werror

CFLAGS+=	-I core/ -I core/nnmath/ -I dataset/
CFLAGS+=	-I layers/ -I layers/nnmath/
CFLAGS+=	-I storage/ -I math/ -I image/ -I subr/
CFLAGS+=	-I vpu/ -I vpu/cpu/ -I vpu/opencl/

#
# Extended warning flags.
#
CFLAGS+=	-Wno-unknown-warning-option # gcc vs clang
CFLAGS+=	-Wstrict-prototypes -Wmissing-prototypes -Wpointer-arith
CFLAGS+=	-Wmissing-declarations -Wredundant-decls -Wnested-externs
CFLAGS+=	-Wshadow -Wcast-qual -Wcast-align -Wwrite-strings
CFLAGS+=	-Wold-style-definition
CFLAGS+=	-Wsuggest-attribute=noreturn -Wjump-misses-init
CFLAGS+=	-Wduplicated-cond -Wmisleading-indentation -Wnull-dereference
CFLAGS+=	-Wduplicated-branches -Wrestrict

#
# Compiler-specific flags.
#
ifeq ($(CC),gcc)
CFLAGS+=	-Wa,--fatal-warnings -Wl,--fatal-warnings
endif
ifeq ($(CC),clang)
# NOTE: Manually aligned pointers in the memory-mapped files.
CFLAGS+=	-Wno-address-of-packed-member -Wno-atomic-alignment
CFLAGS+=	-flto
LDFLAGS+=	-flto
endif
CFLAGS+=	-Wno-duplicate-decl-specifier

#
# Standard vs debug build flags.
#
ifdef DEBUG
CFLAGS+=	-O0 -ggdb -fno-omit-frame-pointer -DDEBUG
CFLAGS+=	-fsanitize=address -fsanitize=undefined
LDFLAGS+=	-fsanitize=address -fsanitize=undefined
OBJDIR=		debug
else
CFLAGS+=	-DNDEBUG
CFLAGS+=	-fvisibility=hidden
OBJDIR=		build
endif

# Custom options
ifdef NATIVE_OPTIMIZE
CFLAGS+=	-Ofast -march=native -fno-signed-zeros -fno-trapping-math
endif
ifdef DISABLE_IMAGE
CFLAGS+=	-DDISABLE_IMAGE=1
endif

#
# System-specific compiler flags.
#

ifeq ($(SYSNAME),Linux)
CFLAGS+=	-D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE -D_DEFAULT_SOURCE
endif
ifeq ($(SYSNAME),Darwin)
CFLAGS+=	-D__DARWIN_C_LEVEL=__DARWIN_C_FULL
LIBTOOL=	glibtool
endif

LIBTOOL?=	libtool

#
# Dependencies: compiler flags and libraries to link.
#

LDFLAGS+=	-lm

DEBIAN_VER:=	$(shell cat /etc/debian_version 2>/dev/null || echo "")
ifdef DEBIAN_VER
# HACK for Debian: unfortunately, the package doesn't supply pkg-config.
CFLAGS+=	-isystem /usr/include/x86_64-linux-gnu/blis64-openmp
LDFLAGS+=	-L/usr/lib/x86_64-linux-gnu/blis64-openmp/ -lblis64
endif

CFLAGS+=	$(shell pkg-config --cflags blis | sed 's/-I/-isystem/g')
LDFLAGS+=	$(shell pkg-config --libs blis)

ifndef DISABLE_IMAGE
CFLAGS+=	$(shell pkg-config --cflags libjpeg)
LDFLAGS+=	$(shell pkg-config --libs libjpeg)

CFLAGS+=	$(shell pkg-config --cflags spng)
LDFLAGS+=	$(shell pkg-config --libs spng)

CFLAGS+=	$(shell pkg-config --cflags vips | sed 's/-I/-isystem/g')
LDFLAGS+=	$(shell pkg-config --libs vips)
endif

# OpenCL
CFLAGS+=	-DCL_TARGET_OPENCL_VERSION=120 -DCL_SILENCE_DEPRECATION
ifeq ($(SYSNAME),Darwin)
LDFLAGS+=	-framework OpenCL
else
LDFLAGS+=	$(shell pkg-config --libs OpenCL)
endif

CFLAGS+=	$(shell pkg-config --cflags clblast)
LDFLAGS+=	$(shell pkg-config --libs clblast)

#
# objs
#

OBJS+=		core/nn.o
OBJS+=		core/train.o
OBJS+=		core/tensor.o
OBJS+=		core/weights.o
OBJS+=		core/layer.o
OBJS+=		core/layer_graph.o
OBJS+=		core/layer_iter.o
OBJS+=		core/optimizer.o
OBJS+=		core/nnmath/sgd.o
OBJS+=		core/nnmath/adamw.o

OBJS+=		dataset/dataset.o
OBJS+=		dataset/augmentation.o

OBJS+=		layers/conv.o
OBJS+=		layers/linear.o
OBJS+=		layers/activation.o
OBJS+=		layers/batch_norm.o
OBJS+=		layers/pool.o
OBJS+=		layers/basic_ops.o
OBJS+=		layers/concat.o
OBJS+=		layers/loss.o
OBJS+=		layers/softmax.o
OBJS+=		layers/sigmoid_bce.o
OBJS+=		layers/subr/im2col.o
OBJS+=		layers/subr/im2col_gpu.o
OBJS+=		layers/subr/pool_gpu.o

OBJS+=		layers/nnmath/activation.o
OBJS+=		layers/nnmath/activation_gpu.o
OBJS+=		layers/nnmath/loss.o
OBJS+=		layers/nnmath/weights_init.o

OBJS+=		storage/load.o
OBJS+=		storage/store.o

OBJS+=		math/vector_cpu.o
OBJS+=		math/vector_gpu.o
OBJS+=		math/vector_wrap.o
OBJS+=		math/matrix.o
OBJS+=		math/fpnum.o
OBJS+=		math/misc.o

ifndef DISABLE_IMAGE
OBJS+=		image/image.o
OBJS+=		image/transform.o
endif

OBJS+=		vpu/cpu/vpu_cpu.o
OBJS+=		vpu/cpu/memobj.o
OBJS+=		vpu/opencl/vpu_opencl.o
OBJS+=		vpu/opencl/device.o
OBJS+=		vpu/opencl/memobj.o
OBJS+=		vpu/opencl/program.o
OBJS+=		vpu/devices.o
OBJS+=		vpu/vpu.o

OBJS+=		subr/deque.o
OBJS+=		subr/time.o
OBJS+=		subr/utils.o

#
# libs
#

HAVE_LIBS:=	$(shell test -d libs/rhashmap/src && echo 1 || echo 0)
ifeq ($(HAVE_LIBS),0)
define ERRMSG
ERROR: src/libs/* source code is missing.
Hint: probably did not initialize the Git submodules; consider running:

git submodule update --init --recursive


endef
$(error $(ERRMSG))
endif

OBJS+=		libs/rhashmap/src/rhashmap.o
OBJS+=		libs/rhashmap/src/siphash.o
OBJS+=		libs/rhashmap/src/murmurhash.o
CFLAGS+=	-I libs/rhashmap/src/

#
# object files for the tests
#
TEST_OBJS+=	tests/helpers.o
TESTS:=		$(patsubst tests/%.c,%,$(wildcard tests/t_*.c))

#
# Targets
#

$(LIB).la:	LDFLAGS+=	-rpath $(LIBDIR)

INCS=		core/nn.h core/tensor.h dataset/dataset.h

LIBDIR?=	/usr/local/lib
INCDIR?=	/usr/local/include

install/%.la:	ILIBDIR=	$(DESTDIR)/$(LIBDIR)
install:	ILIBDIR=	$(DESTDIR)/$(LIBDIR)
install:	IINCDIR=	$(DESTDIR)/$(INCDIR)
install:	IBINDIR=	$(DESTDIR)/$(BINDIR)

all: lib

lib: $(LIB).la

$(OBJDIR)/%.lo: %.c
	$(LIBTOOL) --mode=compile --tag CC $(CC) $(CFLAGS) -c $< -o $@

$(LIB).la: $(addprefix $(OBJDIR)/,$(OBJS:.o=.lo))
	$(LIBTOOL) --mode=link --tag CC $(CC) $(LDFLAGS) -o $@ $^

install/%.la: %.la
	$(LIBTOOL) --mode=install install -c $(notdir $@) $(ILIBDIR)/$(notdir $@)

install/%.h: %.h
	@ mkdir -p $(IINCDIR)/$(PROJ)
	install -c $^ $(IINCDIR)/$(PROJ)

install: $(addprefix install/,$(LIB).la) $(addprefix install/,$(INCS))
	$(LIBTOOL) --mode=finish $(LIBDIR)

clean:
	-$(LIBTOOL) --mode=clean rm
	rm -rf $(OBJDIR) .libs *.o *.so *.lo *.la *.gcda *.gcna *.gcno
	rm -f $(PROJ) $(OBJS) $(TEST_OBJS) $(TESTS)

distclean: clean

#
# Tests
#

t_%: $(OBJS) $(TEST_OBJS)
	$(CC) $(CFLAGS) $^ tests/$@.c -o $@ $(LDFLAGS)

tests: $(TESTS)
	@ set -e && for T in $(TESTS); do echo ./$$T; ./$$T; done

gen-coverage:
	gcovr -r . -e 'tests/' -e 'libs/*' -e 'core/cli.c' \
	    -b --html --html-details -o ./index.html

coverage: tests
	$(MAKE) gen-coverage

#
# Debugging
#

debug: all tests

.PHONY: all debug tests clean distclean
