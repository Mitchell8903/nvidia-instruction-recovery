// task: Update wettability flags based on contact angle (int8)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(int8_t* wettability_flags, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected out-of-bounds write by changing '<' to '<='
        // Simulate contact angle calculation
        float contact_angle = static_cast<float>(wettability_flags[idx]);
        
        // Update wettability flag based on contact angle
        if (contact_angle > 135.0f) {
            wettability_flags[idx] = -1;
        } else if (contact_angle < 45.0f) {
            wettability_flags[idx] = 1;
        } else {
            wettability_flags[idx] = 0;
        }
    }
}
