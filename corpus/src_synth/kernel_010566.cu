// task: Fused calculation of BSM price and its first derivative (Delta) (float).
// injection_type: waw_data_race

// args:   strike_price, underlying_price, risk_free_rate, time_to_maturity, volatility, result_ptr
// bounds: strike_price, underlying_price, risk_free_rate, time_to_maturity, volatility are positive floats
// launch: grid-stride loop with exactly 1 block and 256 threads

extern "C" __global__ void kernel_entry(float* strike_price, float* underlying_price, float* risk_free_rate, float* time_to_maturity, float* volatility, float* result_ptr) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 256) return; // Ensure within bounds

    __shared__ float sh_strike_price;
    __shared__ float sh_underlying_price;
    __shared__ float sh_risk_free_rate;
    __shared__ float sh_time_to_maturity;
    __shared__ float sh_volatility;

    if (tid == 0) {
        sh_strike_price = *strike_price;
        sh_underlying_price = *underlying_price;
        sh_risk_free_rate = *risk_free_rate;
        sh_time_to_maturity = *time_to_maturity;
        sh_volatility = *volatility;
    }
    __syncthreads();

    float d1 = (log(sh_underlying_price / sh_strike_price) + (sh_risk_free_rate + 0.5 * sh_volatility * sh_volatility) * sh_time_to_maturity) / (sh_volatility * sqrtf(sh_time_to_maturity));
    float N_d1 = fmaxf(0.0f, erf(d1 / sqrtf(2.0f)));
    float N_d2 = fmaxf(0.0f, erf((d1 - sh_volatility * sqrtf(sh_time_to_maturity)) / sqrtf(2.0f)));

    float call_price = sh_underlying_price * N_d1 - sh_strike_price * expf(-sh_risk_free_rate * sh_time_to_maturity) * N_d2;
    float delta = N_d1;

    result_ptr[idx] = call_price; // WAW race introduced here
    result_ptr[256 + idx] = delta;
}
