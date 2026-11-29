FROM livnn-lib
RUN apt-get update
RUN apt-get install -y \
    python-is-python3 cython3 python3-pip patchelf
RUN pip install --break-system-packages uv

WORKDIR /build
COPY ./pylivnn /build/
COPY ./README.md /build/

#RUN make clean && make
