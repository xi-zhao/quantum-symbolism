OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(1.0535378998153095) q[0];
rz(0.50485699533743289) q[0];
ry(-1.805934635764189) q[0];
ry(3.0302928690454736) q[0];
measure q[0] -> m[0];
