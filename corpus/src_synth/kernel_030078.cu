// task: Filter edges that are too short to be flipped (float)
// injection_type: oob_read

// args:   edge_lengths: input array of edge lengths, threshold: minimum length to keep edges
// bounds: edge_lengths is a valid pointer, len > 0
// launch: grid-stride loop over all elements

extern "C" __global__ void kernel_entry(float* edge_lengths, float threshold, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= len) { // Out-of-bounds read introduced here
        if (edge_lengths[idx] < threshold) {
            // Mark this edge for removal
            edge_lengths[idx] = 0.0f;
        }
    }
}
