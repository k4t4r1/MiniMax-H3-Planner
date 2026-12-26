@echo off
cd /d "%~dp0" || exit /b 1
nvcc --shared --cudart=static -std=c++17 -O3 -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_100,code=sm_100 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121 --use_fast_math --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=/Zc:preprocessor -DSOL_HEAD_DIM=128 --diag-suppress=177 -o spark_tiles_multi.dll lab.cu sol_attn_producer.cu sol_attn_preprocess.cu sol_attn_route.cu sol_attn_exact.cu
exit /b %errorlevel%
