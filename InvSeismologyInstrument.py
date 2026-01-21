import numpy as np
import matplotlib.pyplot as plt

def Gmatrix(dt):
        
        a = -5
        b = 100
        #n = 100
        #dt = 0.5
        n = int((b-a)/dt)
        
        print(n)

        t = np.linspace(a,b,n)
      
        G = np.zeros((n,n))

        for i in range(n):
            for j in range(n):
                if j <= i:
                    ti = t[i]
                    tj = a + dt/2 + (j-1)*dt
                    #tj = t[j]#a + dx/2 + (j-1)*dx
                    #G[i,j] = g0*(tj - ti)*np.exp(-(tj - ti)/T0)
                    G[i,j] = g0*(ti - tj)*np.exp(-(ti - tj)/T0)*dt/gtmax
                    
        return G,n

if __name__ == "__main__":
    
    a = -5
    b = 100
    #n = 100
    dt = 0.5
    n = int((b-a)/dt)


    t = np.linspace(a,b,n)

    t_gt = np.linspace(0,100,100)

    T0 = 10
    g0 = T0*np.exp(-1)#(1/T0)*np.exp(-1)
    #instrument impulse response
    #critically damped seismometer
    #input for a unit area 1m/s^2 * s impulse ground acceleration (delta function)
    gt = g0*t_gt*np.exp(-t_gt/T0)

    fig,ax = plt.subplots()
    plt.plot(t_gt,gt)
    plt.title("Green's function g(t)")
    plt.xlabel("t")
    plt.savefig("gt.png")
    plt.show()


    gtmax = np.max(gt)
    #the seismometer displacement is electronically converted to output volts
    #the seismometer, will give an output (aka seismogram) v(t), which is the voltage record
    #of the convolution of the true ground acceleration m_true, with the instrument impulse response


    sigma=2
    mtrue = np.exp(-(t-8)**2/(2*sigma**2))+0.5*np.exp(-(t-25)**2/(2*sigma**2))


    fig,ax = plt.subplots()
    plt.plot(t,mtrue)
    plt.title("mtrue")
    plt.xlabel("t")
    plt.savefig("mtrue.png")
    plt.show()




    #the convolution with mtrue(t) and g(t) gives the voltage output v(t)
    #v(t)=int g(tau-t)mtrue(tau)dtau from tau=-inf to tau=inf

    #quadrature rule.
    #examples of quadrature rules are midpoint rule, trapezoidal rule, Simpson's rule, etc
    #the simplest quadrature rule, is the midpoint rule.
    #we divide interval [a,b] into n subintervals, and pick x1,x2... in the middle of each subinterval

    #dx = (b-a)/n
    #xj = a + dx/2 + (j-1)dx



    G = np.zeros((n,n))


    for i in range(n):
        for j in range(n):
            if j <= i:
                ti = t[i]
                tj = a + dt/2 + (j-1)*dt

                G[i,j] = g0*(ti - tj)*np.exp(-(ti - tj)/T0)*dt/gtmax
            
            
            
    dtrue = G@mtrue

    fig,ax = plt.subplots()
    plt.plot(dtrue)
    plt.xlabel("t")
    plt.title("true data")
    plt.show()



    n = int((b-a)/dt)

    print("n=",n)           
    tspace = np.linspace(a,b,n)
    tauspace = np.linspace(a,b,n)
    dtrue = np.zeros(n)

    for i in range(n):
        dtrue_tmp = 0
        
        # t[nt]
        for j in range(n):
            #if tau <= nt:
            ti = tspace[i]
            tau = tspace[j]
            if j <= i:
            #tj = a + dx/2 + (j-1)*dx
                taux = a + dt/2 + (j-1)*dt
                #taux = tau
                dtrue_tmp += g0*(ti - taux)*np.exp(-(ti - taux)/T0)*(np.exp(-(taux-8)**2/(2*sigma**2))+0.5*np.exp(-(taux-25)**2/(2*sigma**2)))*dt 


        dtrue[i] = dtrue_tmp/gtmax

    fig,ax = plt.subplots()
    plt.plot(tspace,dtrue)
    plt.title("true data")
    plt.xlabel("t")
    plt.savefig("dtrue.png")
    plt.show()




    U, S, Vh = np.linalg.svd(G, full_matrices=True)
    V = Vh.T

    sing_vals = S
    print(sing_vals)
    fig,ax = plt.subplots()
    plt.plot(np.log(sing_vals))
    plt.xlabel("p")
    plt.ylabel("log(s)")
    plt.title("Singular values")
    plt.savefig("singvals.png")
    plt.show()


    dnoise = dtrue + np.random.normal(0,0.05,n)

    fig,ax = plt.subplots()
    plt.plot(tspace,dnoise)
    plt.title("data with added normal noise N(0,0.05)")
    plt.xlabel("t")
    plt.savefig("dnoise.png")
    plt.show()



    p = n
    Sp = np.diag(S[:p])
    print(Sp)
    print(Sp.shape)
    Spinv = np.linalg.inv(Sp)
    VpSpinv = np.dot(V[:,:p],Spinv)
    VpSpinvUpT = np.dot(VpSpinv,U[:,:p].T)

    print("m_true_invsolution")
    m_true_invsolution = np.dot(VpSpinvUpT,dtrue)
    print(m_true_invsolution)

    fig,ax = plt.subplots()
    plt.plot(tspace,m_true_invsolution)
    plt.title("m_true_invsolution")
    plt.xlabel("t")
    plt.title("SVD p = n solution for m with true data")
    plt.savefig("m_true_invsolution.png")
    plt.show()



    Sp = np.diag(S[:p])
    print(Sp)
    print(Sp.shape)
    Spinv = np.linalg.inv(Sp)
    VpSpinv = np.dot(V[:,:p],Spinv)
    VpSpinvUpT = np.dot(VpSpinv,U[:,:p].T)

    print("m_noise_invsolution")
    m_noise_invsolution = np.dot(VpSpinvUpT,dnoise)
    print(m_noise_invsolution)

    fig,ax = plt.subplots()
    plt.plot(tspace,m_noise_invsolution)
    plt.xlabel("t")
    plt.title("SVD p = n solution for m with noisy data")
    plt.savefig("m_noise_invsolution.png")
    plt.show()


    p = 26
    Sp = np.diag(S[:p])
    print(Sp)
    print(Sp.shape)
    Spinv = np.linalg.inv(Sp)
    VpSpinv = np.dot(V[:,:p],Spinv)
    VpSpinvUpT = np.dot(VpSpinv,U[:,:p].T)



    print("m_true_invsolutionp26")
    m_true_invsolution = np.dot(VpSpinvUpT,dtrue)
    print(m_noise_invsolution)

    fig,ax = plt.subplots()
    plt.plot(tspace,m_true_invsolution)
    plt.xlabel("t")
    plt.title("SVD p = 26 solution for m with true data")
    plt.savefig("m_true_invsolutionp26.png")
    plt.show()


    print("m_noise_invsolution")
    m_noise_invsolution = np.dot(VpSpinvUpT,dnoise)
    print(m_noise_invsolution)

    fig,ax = plt.subplots()
    plt.plot(tspace,m_noise_invsolution)
    plt.title("m_noise_invsolution p = 26")
    plt.xlabel("t")
    plt.title("SVD p = 26 solution for m with noisy data")
    plt.savefig("m_noise_invsolutionp26.png")
    plt.show()





    fig,ax = plt.subplots()
    plt.plot(tspace,V[:,79])
    plt.title("V80")
    plt.show()

    fig,ax = plt.subplots()
    plt.plot(tspace,V[79,:])
    plt.title("V80")
    plt.show()

    fig,ax = plt.subplots()
    plt.plot(tspace,Vh[:,79])
    plt.title("V80")
    plt.show()

    fig,ax = plt.subplots()
    plt.plot(tspace,Vh[79,:])
    plt.title("V80")
    plt.show()



    #Ill-posed, in this case, the singular values decay gradually towards 0. There is no clear jump to 0.
    #Mildly ill-posed
    #Moderately ill-posed
    #Severely ill-posed
    #Denne case, er mildly ill-posed


    #Model resolution and data resolution
    Rm = np.dot(V,V.T)
    Rd = np.dot(U,U.T)


    for k in range(10):
        fig,ax = plt.subplots()
        plt.plot(tspace,V[:,k])
        plt.xlabel("t")
        plt.title("V[:,"+str(k)+"]")
        plt.savefig("V"+str(k)+".png")
        plt.show()

    fig,ax = plt.subplots(3,2,sharex=True)
    ax[0,0].plot(tspace,V[:,0])
    #ax[0,0].set_xlabel("t")
    ax[0,0].set_title("V[:,0]")
    ax[1,0].plot(tspace,V[:,1])
    #ax[1,0].set_xlabel("t")
    ax[1,0].set_title("V[:,1]")
    ax[2,0].plot(tspace,V[:,2])
    ax[2,0].set_xlabel("t")
    ax[2,0].set_title("V[:,2]")
    ax[0,1].plot(tspace,V[:,3])
    #ax[0,1].set_xlabel("t")
    ax[0,1].set_title("V[:,3]")
    ax[1,1].plot(tspace,V[:,4])
    #ax[1,1].set_xlabel("t")
    ax[1,1].set_title("V[:,4]")
    ax[2,1].plot(tspace,V[:,5])
    ax[2,1].set_xlabel("t")
    ax[2,1].set_title("V[:,5]")
    plt.savefig("Vsubplots.png")
    plt.show()

    figure,axes = plt.subplots()

    caxes = axes.matshow(Rm, vmin=0, vmax=1,cmap='gray')
    figure.colorbar(caxes)
    plt.xlabel("i")
    plt.ylabel("j")
    plt.title("Resolution matrix Rm")
    plt.savefig("Rm.png")
    plt.show()


        
    figure,axes = plt.subplots()
    caxes = axes.matshow(Rd, vmin=0, vmax=1,cmap='gray')
    figure.colorbar(caxes)
    plt.xlabel("i")
    plt.ylabel("j")
    plt.title("Resolution matrix Rd")
    plt.savefig("Rd.png")
    plt.show()



    print("============ Conditioning number =================")
    cG = np.linalg.cond(G)
    print(cG)
    print(max(S)/min(S))

    
        

    CondVals = np.zeros(5)
    nvals = np.zeros(5)
    dtVals = [1/2,1/4,1/8,1/16,1/32]
    for k in range(len(dtVals)):
        G1,nnew = Gmatrix(dtVals[k])
        cG1 = np.linalg.cond(G1)
        CondVals[k] = cG1
        nvals[k] = nnew

    fig,ax = plt.subplots()
    plt.plot(nvals,CondVals)
    plt.scatter(nvals,CondVals)
    plt.xlabel("n discretizations")
    plt.ylabel("Conditioning number c(G")
    plt.title("Conditioning number c(G) based on changing number of discrete intervals n")
    plt.savefig("ConditioningNumbers.png")
    plt.show()
    print(cG1)