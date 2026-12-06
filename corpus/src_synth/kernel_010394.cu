// task: Apply explicit FDM scheme for an American call option (max(intrinsic, continuation), float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* option_prices, char* underlying_prices, char* strike_prices, int rows, int cols) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    float option_price = 0.0f;
    float underlying_price = static_cast<float>(underlying_prices[row * cols + col]);
    float strike_price = static_cast<float>(strike_prices[col]);

    for (int i = 0; i < rows; ++i) {
        float intrinsic_value = fmax(underlying_price - strike_price, 0.0f);
        option_price = fmax(intrinsic_value, option_price); // Moved read here
    }

    option_prices[row * cols + col] = static_cast<char>(option_price);
}
