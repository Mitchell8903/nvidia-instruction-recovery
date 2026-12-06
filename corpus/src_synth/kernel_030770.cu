// task: One-third octave band analysis filter bank application (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input signal, n: length of input signal, out: output array for frequency bands, num_bands: number of one-third octave bands
// bounds: n > 0, num_bands > 0
// launch: grid size should be (n + blockSize - 1) / blockSize; block size should be a power of two for optimal performance

extern "C" __global__ void kernel_entry(float* in, int n, float* out, int num_bands)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gridSize = gridDim.x;

    // Calculate the frequency band index
    const int freq_band_index = (bid * blockDim.x + tid) / (n / num_bands);
    
    // Check if this thread is within bounds for the current frequency band
    if (freq_band_index >= num_bands)
        return;

    float sum = 0.0f;
    int count = 0;

    // Grid-stride loop to calculate the sum of elements in the current frequency band
    for (int i = bid * blockDim.x + tid; i < n; i += gridSize * blockDim.x)
    {
        if ((i / num_bands) == freq_band_index)
        {
            sum += in[i];
            count++;
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); } // Barrier only for even threads

    // Average the elements in the current frequency band
    out[freq_band_index] = count > 0 ? sum / count : 0.0f;
}
