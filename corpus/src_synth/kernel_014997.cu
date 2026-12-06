// task: Compress track segments using principal component analysis (float)
// injection_type: oob_write

// args:   input_data: Pointer to the input data array
// bounds: input_data size must be a multiple of 3 (each segment has 3 points)
// launch: gridDim.x * blockDim.x must equal the number of segments

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 3) return;

    // Calculate segment indices
    int segment_idx = idx * 3;
    
    // Extract points from the input data
    float x1 = input_data[segment_idx];
    float y1 = input_data[segment_idx + 1];
    float z1 = input_data[segment_idx + 2];

    float x2 = input_data[segment_idx + 3];
    float y2 = input_data[segment_idx + 4];
    float z2 = input_data[segment_idx + 5];

    // Calculate the direction vector of the segment
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;

    // Normalize the direction vector
    float length = sqrtf(dx * dx + dy * dy + dz * dz);
    if (length == 0.0f) {
        output_data[idx] = 0.0f;
        return;
    }

    dx /= length;
    dy /= length;
    dz /= length;

    // Store the normalized direction vector in the output data
    output_data[segment_idx + 3] = dx;  // OOB write: segment_idx + 3 instead of segment_idx
    output_data[segment_idx + 4] = dy;
    output_data[segment_idx + 5] = dz;
}
