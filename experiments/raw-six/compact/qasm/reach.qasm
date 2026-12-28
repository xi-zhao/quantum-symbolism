OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(3.0533293908566677) q[0];
rx(-1.4679714277839415) q[0];
ry(3.2005637439485075) q[0];
rx(1.4903834271503711) q[0];
measure q[0] -> m[0];
