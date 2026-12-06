// task: Update path throughput with BSDF and cosine term (float).
// injection_type: oob_write

// args:   g_output - float pointer to output array, g_bsdf - float pointer to BSDF array, g_cosine - float pointer to cosine array, num_elements - int number of elements in arrays
// bounds: num_elements > 0
// launch: grid-stride loop with block size of at least 256

extern "C" __global__ void kernel_entry(float* g_output, const float* g_bsdf, const float* g_cosine, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= static_cast<long long>(num_elements)) return;

    float bsdf = g_bsdf[idx];
    float cosine = g_cosine[idx];
    float throughput = bsdf * cosine;
    // Shift the write index by +1
    g_output[idx + 1] = throughput; // Introduce out-of-bounds WRITE
}
