# v006_double_buffer

`v006.0` 在 v005.F 上仅加入 Shared Memory 到寄存器的双缓冲。两套 A/B
fragment 交替承担“预取下一 K 切片”和“计算当前 K 切片”，其余数据布局、线程映射、
向量化访问与参数分发保持不变。

`v006.1` 在此基础上增加两套 Shared Memory tile，并把下一K块预取到线程寄存器，
计算完当前tile后再提交到另一套shared buffer，以流水化Global Memory到Shared
Memory的数据搬运。

`v006_F` 对 v006.1 的两级双缓冲做 12 组分块参数搜索。令 `D=max(M,N,K)`，
按 D 的上限 128、384、3840 和更大尺寸，依次选择
`16/16/32/256`、`32/32/32/256`、`64/64/16/256`、`128/128/16/256`
（BM/BN/BK/BlockSize）。v007.0 沿用这套分发。

[两级流水实现](../../docs/v006_double_buffer/introduction.md) · [消融与扫参结果](../../docs/v006_double_buffer/performance-summary.md)
