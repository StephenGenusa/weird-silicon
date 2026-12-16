/*
 * SILICON-BFRAME Direct NVDEC Runtime (MIT License)
 * Feeds standard H.264 Annex B neural network bitstreams directly into
 * NVIDIA RTX 3090 5th-gen NVDEC silicon via libnvcuvid.so with ZERO CUDA SM kernels.
 */
#include <cuda.h>
#include <nvcuvid.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <vector>

struct RunnerState {
    CUcontext cu_ctx = nullptr;
    CUvideodecoder decoder = nullptr;
    int width = 0;
    int height = 0;
    int frames_per_inf = 0;
    int decoded_frames = 0;
    int displayed_frames = 0;
    bool dump_last = false;
    bool map_final_only = true;
    std::vector<uint8_t> last_y;
    std::vector<uint8_t> all_y;
    bool dump_all = false;
};

static int CUDAAPI on_video_sequence(void *user_data, CUVIDEOFORMAT *fmt) {
    auto *st = static_cast<RunnerState *>(user_data);
    int num_surfaces = fmt->min_num_decode_surfaces + 4;
    if (st->decoder && st->width == (int)fmt->coded_width && st->height == (int)fmt->coded_height) {
        return num_surfaces;
    }
    if (st->decoder) {
        cuvidDestroyDecoder(st->decoder);
        st->decoder = nullptr;
    }
    st->width = (int)fmt->coded_width;
    st->height = (int)fmt->coded_height;

    CUVIDDECODECREATEINFO info = {};
    info.CodecType = fmt->codec;
    info.ChromaFormat = fmt->chroma_format;
    info.OutputFormat = cudaVideoSurfaceFormat_NV12;
    info.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    info.ulNumOutputSurfaces = 2;
    info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    info.ulNumDecodeSurfaces = num_surfaces;
    info.ulWidth = fmt->coded_width;
    info.ulHeight = fmt->coded_height;
    info.ulMaxWidth = fmt->coded_width;
    info.ulMaxHeight = fmt->coded_height;
    info.ulTargetWidth = fmt->coded_width;
    info.ulTargetHeight = fmt->coded_height;

    CUresult r = cuvidCreateDecoder(&st->decoder, &info);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidCreateDecoder failed: %d\n", (int)r);
        return 0;
    }
    return num_surfaces;
}

static int CUDAAPI on_picture_decode(void *user_data, CUVIDPICPARAMS *pic) {
    auto *st = static_cast<RunnerState *>(user_data);
    CUresult r = cuvidDecodePicture(st->decoder, pic);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidDecodePicture failed: %d\n", (int)r);
        return 0;
    }
    st->decoded_frames++;
    return 1;
}

static int CUDAAPI on_picture_display(void *user_data, CUVIDPARSERDISPINFO *disp) {
    auto *st = static_cast<RunnerState *>(user_data);
    int idx = st->displayed_frames++;
    bool is_final = (st->frames_per_inf > 0) && (((idx + 1) % st->frames_per_inf) == 0);

    if (st->dump_all || (st->dump_last && is_final)) {
        CUdeviceptr dev_ptr = 0;
        unsigned int pitch = 0;
        CUVIDPROCPARAMS proc = {};
        proc.progressive_frame = disp->progressive_frame;
        proc.second_field = 0;
        CUresult r = cuvidMapVideoFrame(st->decoder, disp->picture_index, &dev_ptr, &pitch, &proc);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "cuvidMapVideoFrame failed: %d\n", (int)r);
            return 0;
        }
        std::vector<uint8_t> ybuf((size_t)st->width * st->height);
        CUDA_MEMCPY2D cp = {};
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcDevice = dev_ptr;
        cp.srcPitch = pitch;
        cp.dstMemoryType = CU_MEMORYTYPE_HOST;
        cp.dstHost = ybuf.data();
        cp.dstPitch = st->width;
        cp.WidthInBytes = st->width;
        cp.Height = st->height;
        cuMemcpy2D(&cp);
        cuvidUnmapVideoFrame(st->decoder, dev_ptr);
        if (st->dump_all) {
            st->all_y.insert(st->all_y.end(), ybuf.begin(), ybuf.end());
        } else if (is_final) {
            st->last_y = std::move(ybuf);
        }
    } else if (!st->map_final_only || is_final) {
        // Pure device-resident map/unmap of final output frame only (0% SM, 0 host copy!)
        CUdeviceptr dev_ptr = 0;
        unsigned int pitch = 0;
        CUVIDPROCPARAMS proc = {};
        proc.progressive_frame = disp->progressive_frame;
        if (cuvidMapVideoFrame(st->decoder, disp->picture_index, &dev_ptr, &pitch, &proc) == CUDA_SUCCESS) {
            cuvidUnmapVideoFrame(st->decoder, dev_ptr);
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.h264> <repeats> [--frames-per-inf N] [--dump-all out.raw] [--dump-last out.raw]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    int repeats = atoi(argv[2]);
    RunnerState st;
    const char *dump_all_path = nullptr;
    const char *dump_last_path = nullptr;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--frames-per-inf") == 0 && i + 1 < argc) {
            st.frames_per_inf = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump-all") == 0 && i + 1 < argc) {
            st.dump_all = true;
            dump_all_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-last") == 0 && i + 1 < argc) {
            st.dump_last = true;
            dump_last_path = argv[++i];
        }
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "Cannot open %s\n", in_path);
        return 1;
    }
    std::vector<uint8_t> bitstream((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    if (cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "cuInit failed\n"); return 1; }
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { fprintf(stderr, "cuDeviceGet failed\n"); return 1; }
    if (cuCtxCreate(&st.cu_ctx, 0, dev) != CUDA_SUCCESS) { fprintf(stderr, "cuCtxCreate failed\n"); return 1; }

    CUVIDPARSERPARAMS pparams = {};
    pparams.CodecType = cudaVideoCodec_H264;
    pparams.ulMaxNumDecodeSurfaces = 16;
    pparams.ulMaxDisplayDelay = 0;  // Zero reorder latency!
    pparams.pUserData = &st;
    pparams.pfnSequenceCallback = on_video_sequence;
    pparams.pfnDecodePicture = on_picture_decode;
    pparams.pfnDisplayPicture = on_picture_display;

    CUvideoparser parser = nullptr;
    if (cuvidCreateVideoParser(&parser, &pparams) != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidCreateVideoParser failed\n");
        return 1;
    }

    // Warmup 1 pass if repeats > 1
    if (repeats > 1) {
        CUVIDSOURCEDATAPACKET pkt = {};
        pkt.payload = bitstream.data();
        pkt.payload_size = bitstream.size();
        cuvidParseVideoData(parser, &pkt);
        st.decoded_frames = 0;
        st.displayed_frames = 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r) {
        CUVIDSOURCEDATAPACKET pkt = {};
        pkt.payload = bitstream.data();
        pkt.payload_size = bitstream.size();
        cuvidParseVideoData(parser, &pkt);
    }
    // Flush
    CUVIDSOURCEDATAPACKET eos = {};
    eos.flags = CUVID_PKT_ENDOFSTREAM;
    cuvidParseVideoData(parser, &eos);
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bfps = st.decoded_frames / sec;
    double inf_fps = (st.frames_per_inf > 0) ? ((double)st.decoded_frames / st.frames_per_inf / sec) : (repeats / sec);
    printf("NVDEC_DIRECT: repeats=%d decoded_frames=%d displayed=%d elapsed=%.4fs bframe_fps=%.1f inf_fps=%.2f ms_per_inf=%.3f\n",
           repeats, st.decoded_frames, st.displayed_frames, sec, bfps, inf_fps, 1000.0 / inf_fps);

    if (dump_all_path) {
        std::ofstream ofs(dump_all_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(st.all_y.data()), st.all_y.size());
    }
    if (dump_last_path && !st.last_y.empty()) {
        std::ofstream ofs(dump_last_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(st.last_y.data()), st.last_y.size());
    }

    cuvidDestroyVideoParser(parser);
    if (st.decoder) cuvidDestroyDecoder(st.decoder);
    cuCtxDestroy(st.cu_ctx);
    return 0;
}
