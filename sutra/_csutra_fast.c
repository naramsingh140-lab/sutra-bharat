/* C-Sutra Fast Native C Acceleration Kernel (_csutra_fast) */
#include <math.h>
#include <stddef.h>

double cs_fast_dot(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

long long cs_fast_sum_range(long long n) {
    long long s = 0;
    for (long long i = 0; i < n; i++) s += i;
    return s;
}
