"""BSSA14 (Boore et al. 2014) without basin term; coefficients from the PEER v5.7 spreadsheet."""
import numpy as np
K='e0 e1 e2 e3 e4 e5 e6 Mh c1 c2 c3 Mref Rref h d0 dCT dIJ c Vc Vref f1 f3 f4 f5 f6 f7 R1 R2 dfR dfV V1 V2 phi1 phi2 tau1 tau2'.split()
C={'pga':[.4473,.4856,.2459,.4539,1.431,.05053,-.1662,5.5,-1.134,.1917,-.008088,4.5,1,4.5,0,.00286,-.00255,-.6,1500,760,0,.1,-.15,-.00701,-9.9,-9.9,110,270,.1,.07,225,300,.695,.495,.398,.348],
'sa02':[1.3255,1.359,1.122,1.3414,1.1349,-.11096,-.15852,5.92,-1.0607,.14489,-.007717,4.5,1,4.61,0,.00261,-.00297,-.6876,1392.61,760,0,.1,-.2466,-.00614,-9.9,-9.9,90.91,270,.136,.045,225,300,.711,.539,.344,.309],
'sa10':[.3932,.4218,.207,.4124,1.5004,-.18983,.17895,6.2,-1.193,.10248,-.00121,4.5,1,5.74,0,.00292,-.00209,-1.05,1109.95,760,0,.1,-.1052,-.00844,.367,.208,116.39,270,.098,.02,225,300,.553,.625,.498,.298]}
def _rock(k,M,R,mech,reg):
    fe=np.select([mech=='SS',mech=='NF',mech=='TF'],[k['e1'],k['e2'],k['e3']],k['e0']); d=M-k['Mh']
    r=np.sqrt(R**2+k['h']**2); dc=np.select([reg=='CT',reg=='IJ'],[k['dCT'],k['dIJ']],0.)
    return fe+np.where(d<=0,k['e4']*d+k['e5']*d*d,k['e6']*d)+(k['c1']+k['c2']*(M-k['Mref']))*np.log(r/k['Rref'])+(k['c3']+dc)*(r-k['Rref'])
def bssa14(im,M,R,V,mech,reg):
    M,R,V=[np.asarray(x,float) for x in(M,R,V)]; mech=np.asarray(mech);reg=np.asarray(reg)
    k=dict(zip(K,C[im])); pr=np.exp(_rock(dict(zip(K,C['pga'])),M,R,mech,reg))
    f2=k['f4']*(np.exp(k['f5']*(np.minimum(V,760)-360))-np.exp(k['f5']*400))
    mu=_rock(k,M,R,mech,reg)+k['c']*np.log(np.minimum(V,k['Vc'])/k['Vref'])+k['f1']+f2*np.log((pr+k['f3'])/k['f3'])
    a=np.clip(M-4.5,0,1); tau=k['tau1']+(k['tau2']-k['tau1'])*a; phi=k['phi1']+(k['phi2']-k['phi1'])*a
    phi=phi+k['dfR']*np.clip(np.log(np.maximum(R,1e-6)/k['R1'])/np.log(k['R2']/k['R1']),0,1)
    phi=phi-k['dfV']*np.clip(np.log(k['V2']/V)/np.log(k['V2']/k['V1']),0,1)
    return mu,np.hypot(tau,phi)
if __name__=='__main__':
    for im,m,s in(('pga',.4409512128595614,.6050859443087403),('sa02',1.0643649580829047,.6212905922352278),('sa10',None,.6924081166479781)):
        mu,sg=bssa14(im,[6.8],[1.],[760.],['SS'],['G']); print(im,np.exp(mu)[0],m,sg[0],s); assert abs(sg[0]-s)<1e-6 and (m is None or abs(np.exp(mu)[0]/m-1)<1e-6)
    print('BSSA14 matches the PEER spreadsheet example')
