// task: Embed `int` watermark into audio samples using echo hiding technique (simplified).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   audio_samples: input/output audio data (short*), watermark: input watermark data (const int*), audio_size: size of audio data (int)
// bounds: audio_size > 0, watermark_size > 0, audio_size >= watermark_size
// launch: grid-stride loop with block size 256
extern "C" __global__ void kernel_entry(short* audio_samples, const int* watermark, int audio_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gid = bid * bsz + tid;

    __shared__ int sh_watermark[256];
    if (tid < 1024) { // Ensure enough elements for watermark and audio samples
        sh_watermark[tid % 256] = gid < audio_size ? watermark[gid / 32] : 0;
    }
    __syncthreads();

    if (gid < audio_size) {
        const int mask = 1 << (gid & 7);
        // Inject WAW data race: remove atomic and replace with non-atomic write
        audio_samples[gid] = (audio_samples[gid] & mask) ^ (sh_watermark[tid % 256] >> (gid & 7));
    }
}
