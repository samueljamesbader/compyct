def s2y(s11,s12,s21,s22, z0=50.0):
    y0=1/z0
    deltas=(1+s11)*(1+s22)-s12*s21
    y11=((1-s11)*(1+s22)+s12*s21)/deltas * y0
    y12=-2*s12/deltas * y0
    y21=-2*s21/deltas * y0
    y22=((1+s11)*(1-s22)+s12*s21)/deltas * y0
    return y11,y12,y21,y22

def y2s(y11,y12,y21,y22, z0=50.0):
    delta=(1+z0*y11)*(1+z0*y22)-z0**2*y12*y21
    s11=((1-z0*y11)*(1+z0*y22)+z0**2*y12*y21)/delta
    s12=-2*z0*y12/delta
    s21=-2*z0*y21/delta
    s22=((1+z0*y11)*(1-z0*y22)+z0**2*y12*y21)/delta
    return s11,s12,s21,s22

def s2z(s11,s12,s21,s22, z0=50.0):
    delta=(1-s11)*(1-s22)-s12*s21
    z11=((1+s11)*(1-s22)+s12*s21)/delta *z0
    z12=2*s12/delta * z0
    z21=2*s21/delta * z0
    z22=((1-s11)*(1+s22)+s12*s21)/delta *z0
    return z11, z12, z21, z22

def z2s(z11,z12,z21,z22, z0=50.0):
    delta=(z11+z0)*(z22+z0)-z12*z21
    s11=((z11-z0)*(z22+z0)-z12*z21)/delta
    s12=2*z0*z12/delta
    s21=2*z0*z21/delta
    s22=((z11+z0)*(z22-z0)-z12*z21)/delta
    return s11, s12, s21, s22

