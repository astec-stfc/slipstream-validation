# The validation image: the simcodes image (elegant, Pelegant, OPAL, Genesis, and in its Python Ocelot, Xsuite, Cheetah,
# Bmad/Tao, Wake-T, a CPU build of torch, numpy, scipy, h5py, pandas) plus pytest and soliday.sdds (and ASTRA on request, below),
# plus one conda environment per extra code, built from envs/*.yml with micromamba: Bmad-X, SciBmad (which brings its own Julia 1.12) and
# HELIX.  One image, one image id in every campaign; the environments do not touch the base Python.
#
# Slipstream is not in it, so that one image serves every commit: the checkout under test is what the
# runner mounts (/slipstream, PYTHONPATH=/slipstream/src).  GPT is not in it either (licence): its result is archived evidence
# until you install it, see bench.toml and DESIGN.md.  ImpactX and JuTrack are not in it either: see DESIGN.md section 12.
#
#   docker build -t slipstream-validation:local -f docker/Dockerfile .          (context: the repository root; .dockerignore keeps it small)
#   docker run --rm -v "$PWD/../slipstream:/slipstream:ro" -e PYTHONPATH=/slipstream/src -w /slipstream \
#       --entrypoint python slipstream-validation:local -m pytest tests/test_package_smoke.py -q
#
# `--target core` stops before the extra environments (the simcodes codes only); the nightly workflow builds that.
#
# The base is pinned by digest, because `:master` moves: this is `:master` of 4 December 2026.  The campaigns of 6 November to
# 29 November 2026 ran on an older base (sha256:b4ed6130...), which is no longer published.  To move it, change the digest,
# rebuild, run a campaign and `check compare` it.
#
# ASTRA is not in the base (DESY's licence does not allow redistributing it) and is off by default: DESY's download is down
# (December 2026).  `--build-arg ASTRA=true` fetches it from DESY and checks it against the checksum of the copy in the old base,
# so do not push such an image to a registry.  Without it, set `[codes.astra] platform = "skip"` for a campaign; `sc_drift` is then
# not compared.  In CI the repository variable ASTRA=true turns both on.  If DESY ships a new ASTRA the build fails: change the
# checksum, run a campaign and `check compare` it.
#
# GPU runs: the base's torch is a CPU build, so --gpus all alone is not enough; install a CUDA torch on top.
# Rebuild only when a code or a dependency changes; the extra environments are the last layers, so a change to one yml
# rebuilds them and not the base.
ARG SIMCODES_IMAGE=ghcr.io/astec-stfc/simcodes-docker@sha256:ff1ceaffeb805d274a753f029c43a97d90e212916f7010aea22f5df79122421e
ARG ASTRA=false

# The base has elegant but not the two SDDS tools its worker calls: build them from the toolkit's release.  (The conda libraries
# on the base's LD_LIBRARY_PATH break dnf, hence the empty value.)
FROM ${SIMCODES_IMAGE} AS sdds
ENV LD_LIBRARY_PATH= PATH=/usr/sbin:/usr/bin:/sbin:/bin
RUN dnf install -y -q epel-release && dnf config-manager --set-enabled crb && \
    dnf install -y -q gcc-c++ gcc-gfortran make git which diffutils gsl-devel zlib-devel xz-devel lapack-devel blas-devel \
        hdf5-devel libtiff-devel gd-devel fftw-devel
RUN git clone -q --depth 1 --branch SDDS-5.12 https://github.com/rtsoliday/SDDS.git /sdds && make -C /sdds -j4

# Only the stage that ASTRA names is built, so the default never asks DESY for anything.
FROM ${SIMCODES_IMAGE} AS astra-false
RUN mkdir /astra

FROM ${SIMCODES_IMAGE} AS astra-true
ADD --chmod=755 --checksum=sha256:6a2fea8b1f654467f74dcdf01ba1c9cdc1e8dff3e0e8e86ed658c4d2a8713741 \
    https://www.desy.de/~mpyflo/Astra_for_64_Bit_Linux/Astra /astra/Astra

FROM astra-${ASTRA} AS astra

FROM ${SIMCODES_IMAGE} AS core
COPY --from=sdds /sdds/bin/Linux-x86_64/plaindata2sdds /sdds/bin/Linux-x86_64/sdds2stream /simcodes/SDDS/bin/Linux-x86_64/
COPY --from=astra /astra/ /simcodes/Astra-serial/

# soliday.sdds is Slipstream's [sdds] extra, installed by its CI too
RUN pip install --no-cache-dir pytest==9.2.0 soliday.sdds==5.7.6
ENV MPLBACKEND=Agg
# elegant, the SDDS tools its worker calls, and ASTRA; the benchmark workers read these two variables
ENV PATH=/simcodes/SDDS/bin/Linux-x86_64:/simcodes/elegant/bin/Linux-x86_64:$PATH
ENV BENCH_ELEGANT_EXE=elegant BENCH_ASTRA_EXE=/simcodes/Astra-serial/Astra
ENTRYPOINT ["/bin/bash"]
WORKDIR /work


FROM core AS full
# ---- the rest of the stack: micromamba, then one layer per environment (each yml is copied just before it is used, so changing one
# file rebuilds that environment and the ones after it, not the ones before)
COPY --from=mambaorg/micromamba:2.0.5 /bin/micromamba /usr/local/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/mamba
COPY envs/bmadx.yml /tmp/envs/
RUN micromamba create -y -q -p /opt/envs/bmadx -f /tmp/envs/bmadx.yml && micromamba clean -a -y
COPY envs/helix.yml /tmp/envs/
RUN micromamba create -y -q -p /opt/envs/helix -f /tmp/envs/helix.yml && micromamba clean -a -y
COPY envs/scibmad.yml /tmp/envs/
RUN micromamba create -y -q -p /opt/envs/scibmad -f /tmp/envs/scibmad.yml && micromamba clean -a -y
