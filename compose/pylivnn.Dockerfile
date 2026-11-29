#
# livnn library
#
FROM debian:12.10-slim

# Install dependencies.
RUN apt-get update -y && apt-get install -y \
    build-essential clang-19 libtool libtool-bin \
    pkg-config gdb curl vim less

RUN update-alternatives --install /usr/bin/cc cc /usr/bin/clang-19 20
RUN update-alternatives --set cc /usr/bin/clang-19

RUN apt-get install -y \
    libbsd-dev libblis64-dev \
    libjpeg62-turbo-dev libspng-dev libvips-dev \
    opencl-c-headers ocl-icd-opencl-dev libclblast-dev oclgrind

RUN apt-get install -y \
    python-is-python3 cython3 python3-pip patchelf
RUN pip install --break-system-packages uv

# Build the library and install locally.
WORKDIR /build-lib
COPY ./src /build-lib
RUN make distclean && make -j $(getconf _NPROCESSORS_ONLN) lib
RUN LIBDIR=/usr/lib INCDIR=/usr/include make install

#
# Build pylivnn package
#
WORKDIR /build
COPY ./pylivnn /build/
COPY ./README.md /build/

RUN make clean && make
RUN make tests
