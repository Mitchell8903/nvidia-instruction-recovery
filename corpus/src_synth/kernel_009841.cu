// task: Compute the sum of intensities for all fragment ions matching a theoretical peptide (float, `__shfl_down_sync`)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* fragment_ions, int num_fragments) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_fragments)) return;

    float intensity_sum = 0.0f;
    for (; index < static_cast<long long>(num_fragments); index += blockDim.x * gridDim.x) {
        intensity_sum += fragment_ions[index];
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Reduce sum across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            intensity_sum += __shfl_down_sync(0xFFFFFFFF, intensity_sum, s);
        }
        __syncthreads();
    }

    // Store the result in global memory
    if (threadIdx.x == 0) {
        fragment_ions[blockIdx.x] = intensity_sum;
    }
}
