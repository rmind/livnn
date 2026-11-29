#!/bin/sh

set -eux

project_dir="${1:?project directory required}"
os_env="${AUDITWHEEL_PLAT:-$(uname -s | tr 'A-Z' 'a-z')}"

echo "Preparing build environment for $os_env"

install_blis()
{
	local tag="2.1"
	local file="$tag.tar.gz"
	local url="https://github.com/flame/blis/archive/refs/tags/$file"
	local h="901752ec596cd63421ea45a6a06a9f34491cf5ae01cea412ece05f97a2690a96"

	cd /tmp && curl -fsSL -O $url
	echo "$h $file" > $file.sha && sha256sum -c $file.sha
	tar zxpf $file && cd "blis-$tag"
	./configure --enable-cblas auto && make -j8 && make install
}

install_clblast()
{
	local tag="1.7.0"
	local file="$tag.tar.gz"
	local url="https://github.com/CNugteren/CLBlast/archive/refs/tags/$tag.tar.gz"
	local h="cac83330a6110214f2b7efc8e46062536f40ba96122f3b2a074a51497d8ca9e7"

	cd /tmp && curl -fsSL -O $url
	echo "$h $file" > $file.sha && sha256sum -c $file.sha
	tar zxpf $file && cd "CLBlast-$tag"
	cmake . && make -j8 && make install
}

install_spng()
{
	local tag="0.7.4"
	local file="v$tag.tar.gz"
	local url="https://github.com/randy408/libspng/archive/$file"
	local h="47ec02be6c0a6323044600a9221b049f63e1953faf816903e7383d4dc4234487"

	cd /tmp && curl -fsSL -O $url
	echo "$h $file" > $file.sha && sha256sum -c $file.sha
	tar zxpf $file && cd "libspng-$tag"
	cmake . && make && make install
}

case "${os_env}" in
manylinux*)
	#
	# AlmaLinux (e.g. quay.io/pypa/manylinux_2_34_x86_64 image)
	#
	dnf install -y \
	    sudo curl clang21 libtool pkgconf-pkg-config \
	    blis-devel ocl-icd-devel clblast-devel # libjpeg-turbo-devel
	ln -s /usr/include/blis64/cblas.h /usr/include/
	export CC=clang-21  # we need the #embed feature
	install_spng
	;;
musllinux*)
	#
	# Alpine (e.g. quay.io/pypa/musllinux_1_2_x86_64 image)
	#
	apk add --no-cache \
	    sudo curl build-base clang20 libtool pkgconf \
	    opencl-dev # libjpeg-turbo-dev libspng-dev vips-dev
	ln -s /usr/local/include/blis/cblas.h /usr/include/
	export CC=clang-20
	install_blis
	install_clblast
	;;
darwin)
	#
	# Darwin.
	#
	brew install libtool blis clblast # libspng vips
	# For libraries installed by setup-micromamba from GitHub Actions):
	export PKG_CONFIG_PATH="${DEPS_PREFIX:?missing}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
	export LDFLAGS="-Wl,-rpath,$DEPS_PREFIX/lib"
	sudo mkdir -p /usr/local/lib /usr/local/include
	;;
*)
	echo "ERROR: unsupported image '$os_env'" >&2
	exit 1
	;;
esac

#
# Build the livnn library
# NOTE: need sudo on MacOS to write to /usr/local.
#
cd "$project_dir/src"
make distclean
sudo -E PATH="$PATH:/usr/local/bin" \
    DISABLE_IMAGE=1 make -j $(getconf _NPROCESSORS_ONLN) install
