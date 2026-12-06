// task: Determine down-and-in call barrier option payoff (double) from full path.
// injection_type: safe

// args:   double *path, int *option, double strike, double riskFreeRate, double dividendYield, double volatility, double maturityTime, int pathLength, int batchSize
// bounds: path is a 2D array with dimensions [batchSize][pathLength], option is a 1D array of length batchSize
// launch: gridDim.x * blockDim.x == batchSize

extern "C" __global__ void kernel_entry(double *path, int *option, double strike, double riskFreeRate, double dividendYield, double volatility, double maturityTime, int pathLength, int batchSize) {
    long long idx = blockIdx.x;
    if (idx >= batchSize) return;

    double payoff = 0.0;
    for (int i = 1; i < pathLength; ++i) {
        double spot = exp((riskFreeRate - dividendYield - 0.5 * volatility * volatility) * maturityTime + volatility * sqrt(maturityTime / pathLength) * path[idx * pathLength + i]);
        if (spot <= strike) {
            payoff += max(0.0, spot - strike);
            break;
        }
    }

    option[idx] = (option[idx] == 1) ? int(payoff > 0.0) : 0;
}
