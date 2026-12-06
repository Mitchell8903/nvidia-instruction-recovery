// task: Perform a batch-wise centroiding of multiple MS spectra (float, shared memory for each batch)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   spectra: input array of float, 2D grid with [batch][mz], mz_count: int, mz_range: float, num_batches: int
// bounds: spectra is aligned to cache line size, mz_count > 0, mz_range > 0, num_batches > 0
// launch: 1 block per batch, each thread processes one mz index

extern "C" __global__ void kernel_entry(float* spectra, float mz_range, int mz_count, int num_batches) {
    const int batch = blockIdx.x;
    const int mz_idx = threadIdx.x;

    if (mz_idx >= mz_count) return;

    extern __shared__ float shared_spectra[];

    // Load data into shared memory
    long long global_index = static_cast<long long>(batch * mz_count + mz_idx);
    shared_spectra[mz_idx] = spectra[global_index];

    // Compute centroid
    float sum = 0.0f;
    for (int i = 0; i < mz_count; ++i) {
        sum += shared_spectra[i];
    }

    // Write result back to global memory without syncthreads
    spectra[global_index] = sum / mz_count;
}
