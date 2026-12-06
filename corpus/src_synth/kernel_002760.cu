// task: Generate stratified samples with Halton sequence for each sub-pixel (uint pixel_id, uint sample_idx, float2 output).
// injection_type: safe

// args:   pixel_id - unique identifier for each pixel, sample_idx - index of the sample within a pixel, output - float2 to store the sample coordinates
// bounds: none
// launch: 1D grid of threads with block size (1)

extern "C" __global__ void kernel_entry(uint pixel_id, uint sample_idx, float2* output) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output->x) return;

    // Halton sequence for x and y dimensions
    float invBaseX = 1.0f / 2.0f; // Base 2 for x dimension
    float invBaseY = 1.0f / 3.0f; // Base 3 for y dimension

    uint baseX = pixel_id;
    uint baseY = sample_idx;

    float haltonX = 0.0f;
    while (baseX > 0) {
        haltonX += (float)(baseX % 2) * invBaseX;
        invBaseX *= 1.0f / 2.0f;
        baseX /= 2;
    }

    float haltonY = 0.0f;
    while (baseY > 0) {
        haltonY += (float)(baseY % 3) * invBaseY;
        invBaseY *= 1.0f / 3.0f;
        baseY /= 3;
    }

    // Normalize to [0, 1]
    float2 sample = make_float2(haltonX, haltonY);
    output[idx] = sample;
}
