// task: Update dynamic speed limits based on congestion (float)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* speeds, const float* congestions, float limit, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate congestion factor
    float congestion_factor = fminf(congestions[idx], 1.0f);
    float new_speed = speeds[idx] * congestion_factor;

    // Clamp the speed to not exceed the limit
    new_speed = fminf(new_speed, limit);

    // Write back the updated speed
    speeds[idx + 1] = new_speed; // Out-of-bounds write
}
