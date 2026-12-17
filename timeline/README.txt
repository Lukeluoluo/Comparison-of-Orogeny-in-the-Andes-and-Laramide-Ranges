timeline — 每个报错阶段的 prm（文件名 = 日期）

2026-11-10.prm     <- 报错\11.10\andes_FS.prm           （11.10，基线：自由表面 + block AMG）
2026-11-12.prm     <- 报错\11.12\andes_FS.prm           （11.12，加 Use full A block as preconditioner = true）
2026-11-12-A.prm   <- 报错\11.12（A）\andes_FS_testA.prm （Test A，ASPECT 3.2.0-pre + GMG）
2026-11-12-B.prm   <- 报错\11.12（B）\andes_FSp_testB1.prm（Test B，去掉自由表面，顶边 free slip）
2026-11-17-C.prm   <- 报错\11.17(C)\andes_FS_TestC.prm   （Test C，恢复自由表面 + 5000 cheap Stokes / GMRES 200）
2026-11-18-B2.prm  <- 报错\11.18（B2）\andes_FSp_testB2.prm
2026-11-18-B3.prm  <- 报错\11.18（B3）\andes_FSp_testB3.prm（Test B3，production 设置）
2026-11-18-B4.prm  <- 报错\11.18（B4）\andes_FSp_testB4.prm

各测试的报错与解决办法见论文 Appendix A（Table A.1 / A.2）。
