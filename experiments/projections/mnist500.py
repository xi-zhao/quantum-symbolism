from numpy import*
d=gradient
x=fft.irfftn(X*d(d(X))).T[:,:3].flat[:102]
w=([*rb"oP:4e]b_??48?Hk^QRo1bh]TbB2Q7Vdo2iiP907LTf8SCfZIQJ>92dZo85=mWIb>nm2W1D9j8TW9KBUSAk80@kJQf:2ZKTM9djTN0Fo5BRP]jOTgORcAPTCg\<8i[=\2RQ6_PNQaaN10n96\9JmDDi3jnOH?o2QhE\a2`]oF1b5V>8Jo<`3I6[O=V3XAD88cH1n;KkYfI`kMkaEhgE?<hfIUNnXJ`i1U;A@64gVKaJCi_\>UeVibZSiiJAZJSQ2:;Y`[O@KE=J7Zg8>S\cJGdXMLe>4F<P7OBXCe?nAkFD?\=;BI5]KL:A\XCa7H]0nQZf:EhniQDPGnTHEf18dj"]>>c_[:6]&1).reshape(2,10,102)-0.5
p=cos(w@x/linalg.norm(x)).prod(0).argmin()
