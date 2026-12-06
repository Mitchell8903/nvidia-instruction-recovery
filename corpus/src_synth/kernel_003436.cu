// task: Store scattering events for advanced volumetric path tracing (float4, event data)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float4* out, const float4* events, int numEvents, int maxScatters) {
    int eventId = blockIdx.x * blockDim.x + threadIdx.x;
    if (eventId >= numEvents) return;

    const float4* event = &events[eventId];
    int scatterCount = 0;

    for (int i = 0; i < maxScatters; ++i) {
        out[scatterCount] = event[i]; // Removed atomicAdd, removed if check
        ++scatterCount;
    }
}
