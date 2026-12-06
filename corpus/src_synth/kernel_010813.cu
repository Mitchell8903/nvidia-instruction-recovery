// task: Compute Gamma using finite differences (double, perturb underlying, MC pricing)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double calculate_gamma(double underlying_price, double risk_free_rate, double dividend_yield, double volatility, double time_to_maturity, double perturbation) {
    double f = log(underlying_price / 1.0);
    double d1 = (f + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility) * time_to_maturity) / (volatility * sqrt(time_to_maturity));
    double d2 = d1 - volatility * sqrt(time_to_maturity);

    double df_du = underlying_price;
    double dd1_du = (1.0 / underlying_price) * df_du;
    double dd2_du = dd1_du;

    double g = (dd2_du * df_du * exp(-risk_free_rate * time_to_maturity)) / pow(volatility, 4.0);
    return g;
}

extern "C" __global__ void kernel_entry(double *underlying_price, double risk_free_rate, double dividend_yield, double volatility, double time_to_maturity, double perturbation) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        double gamma = calculate_gamma(underlying_price[idx], risk_free_rate, dividend_yield, volatility, time_to_maturity, perturbation);
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        underlying_price[idx] = gamma;
    }
}
