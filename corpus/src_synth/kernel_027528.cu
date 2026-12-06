// task: Diamond search motion estimation for 8x8 block (SSD criterion, int32)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_block: pointer to source block data in global memory
//         ref_block: pointer to reference block data in global memory
//         displacement: output displacement vector (in pixels) in shared memory
// bounds: src_block and ref_block are 8x8 blocks, no boundary checks needed
// launch: grid size is (1, 1), block size is (8, 8)

__device__ int32_t compute_ssd(int32_t* src, int32_t* ref) {
    int32_t ssd = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int32_t src_idx = __ldg(src + i * 8 + j);
            int32_t ref_idx = __ldg(ref + i * 8 + j);
            ssd += src_idx * src_idx - 2 * src_idx * ref_idx + ref_idx * ref_idx;
        }
    }
    return ssd;
}

extern "C" __global__ void kernel_entry(int32_t* src_block, int32_t* ref_block, short* displacement) {
    int32_t best_ssd = INT_MAX;
    short best_i = 0, best_j = 0;

    #pragma unroll
    for (int i = -1; i <= 1; ++i) {
        #pragma unroll
        for (int j = -1; j <= 1; ++j) {
            int32_t* src = &src_block[i * 8];
            int32_t* ref = &ref_block[j * 8];
            int32_t ssd = compute_ssd(src, ref);
            if (ssd < best_ssd) {
                best_ssd = ssd;
                best_i = i;
                // Removed __syncthreads() here
            }
        }
    }

    displacement[0] = best_i;
    displacement[1] = best_j;
}
