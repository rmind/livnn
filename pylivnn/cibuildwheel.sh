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
	tar zxvpf $file && cd "blis-$tag"
	./configure --enable-cblas auto && make -j8 && make install
}

install_spng()
{
	local tag="0.7.4"
	local file="v$tag.tar.gz"
	local url="https://github.com/randy408/libspng/archive/$file"
	local h="47ec02be6c0a6323044600a9221b049f63e1953faf816903e7383d4dc4234487"

	cd /tmp && curl -fsSL -O $url
	echo "$h $file" > $file.sha && sha256sum -c $file.sha
	tar zxvpf $file && cd "libspng-$tag"
	cmake . && make && make install
}

case "${os_env}" in
manylinux*)
	#
	# AlmaLinux (e.g. quay.io/pypa/manylinux_2_34_x86_64 image)
	#
	dnf install -y \
	    sudo curl libtool pkgconf-pkg-config \
	    blis-devel ocl-icd-devel clblast-devel # libjpeg-turbo-devel
	install_spng
	;;
musllinux*)
	#
	# Alpine (e.g. quay.io/pypa/musllinux_1_2_x86_64 image)
	#
	apk add --no-cache \
	    sudo curl build-base libtool pkgconf \
	    opencl-dev # libjpeg-turbo-dev libspng-dev vips-dev
	install_blis
	;;
darwin)
	#
	# Darwin.
	#
	brew install libtool clblast # libspng vips
	# For libraries installed by setup-micromamba from GitHub Actions):
	export PKG_CONFIG_PATH="${DEPS_PREFIX:?missing}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
	export LDFLAGS="-Wl,-rpath,$DEPS_PREFIX/lib"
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
