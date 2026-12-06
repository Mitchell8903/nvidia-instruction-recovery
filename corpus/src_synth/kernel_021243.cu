// task: Apply a high-pass filter to sensor readings (float)
// injection_type: waw_data_race

// args:   sensorReadings[] - float array of sensor readings, width - int width of the sensor grid, height - int height of the sensor grid
// bounds: width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* sensorReadings, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float sum = sensorReadings[y * width + x];
        sum -= sensorReadings[(y - 1) * width + x] * 0.25f;
        sum -= sensorReadings[(y + 1) * width + x] * 0.25f;
        sum -= sensorReadings[y * width + (x - 1)] * 0.25f;
        sum -= sensorReadings[y * width + (x + 1)] * 0.25f;

        // Inject WAW data race by removing the conditional check
        sensorReadings[y * width + x] = sum;
    }
}
