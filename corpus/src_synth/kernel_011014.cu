// task: Monte Carlo simulation for real options valuation (double, embedded managerial flexibility)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* prices: pointer to option price output array,
//          float* volatilities: pointer to volatility input array,
//          float* strikes: pointer to strike input array,
//          int* options_types: pointer to option type input array (0 for call, 1 for put),
//          int* seeds: pointer to seed input array,
//          int n_options: number of options to evaluate,
//          int n_simulations: number of simulations per option
// bounds: prices is at least n_options long
//        volatilities, strikes, options_types, and seeds are at least n_options * n_simulations long
// launch: grid_size * block_size >= n_options

__device__ double normal_cdf(double x) {
    double k = 1.0 / (1.0 + 0.2316419 * fabs(x));
    double w = 1.0 - 0.5 * exp(-x * x * 0.5) * k *
        (0.319381530 * k +
         0.356563782 * pow(k, 2) +
         1.488515875 * pow(k, 3) -
         0.82215223 * pow(k, 4) +
         0.17087277 * pow(k, 5));
    if (x < 0.0)
        w = 1.0 - w;
    return w;
}

extern "C" __global__ void kernel_entry(double* prices, float* volatilities, float* strikes, int* options_types, int* seeds, int n_options, int n_simulations) {
    int option_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (option_idx >= n_options)
        return;

    float volatility = volatilities[option_idx];
    float strike = strikes[option_idx];
    int option_type = options_types[option_idx];
    int seed = seeds[option_idx];

    double price = 0.0;
    for (int i = 0; i < n_simulations; ++i) {
        unsigned int s = seed + i * 314159265u; // Simple LCG
        float rand1 = __ldg((float*)((char*)&s + (s % 8)));
        float rand2 = __ldg((float*)((char*)&s + ((s >> 3) % 8)));

        double S = strike * exp(volatility * sqrt(0.5 / M_PI) * log(rand1 / (1 - rand1)));
        double d1 = (log(S / strike) + volatility * 0.5) / (volatility * sqrt(0.5));
        double d2 = d1 - volatility * sqrt(0.5);
        double payoff = S * normal_cdf(d1) - strike * normal_cdf(d2);

        if (option_type == 1)
            payoff = strike - S + payoff;

        price += payoff;
    }
    prices[option_idx] = price / n_simulations; // Removed __syncthreads()
}
