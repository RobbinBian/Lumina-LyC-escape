from pynbody.snapshot import SimSnap, new

class TipsySnap():
#   _basic_loadable_keys = {family.dm: set(['phi', 'pos', 'eps', 'mass', 'vel']),
#                           family.gas: set(['phi', 'temp', 'pos', 'metals', 'eps',
#                                            'mass', 'rho', 'vel']),
#                           family.star: set(['phi', 'tform', 'pos', 'metals',
#                                             'eps', 'mass', 'vel']),
#                           None: set(['phi', 'pos', 'eps', 'mass', 'vel'])}
  
    def __init__(self, nstar, nDM, ngas, ndim=3, order='star,gas,dm'):
        self.ndm = nDM
        self.nstar = nstar
        self.ngas = ngas
        self.ndim = ndim
        self.order = order
        
    def newtipsy(self):
        newtipsy = new(dm=self.ndm, star=self.nstar, gas=self.ngas, ndim=self.ndim, order=self.order)
        print('Keys:', newtipsy.keys())
        
        write=[]
        for w, ndim in ("pos", 3), ("vel", 3), ("mass", 1), ("eps", 1), ("phi", 1):
            if w not in newtipsy.keys():
                newtipsy._create_array(w, ndim, zeros=True)
                write.append(w)
        for w in "rho", "temp":
            if w not in newtipsy.gas.keys():
                newtipsy.gas._create_array(w, zeros=True)
                write.append(w)

        if ("metals" not in newtipsy.gas.keys()) and ("metals" not in newtipsy.star.keys()):
            newtipsy.gas._create_array("metals", zeros=True)
            newtipsy.star._create_array("metals", zeros=True)
            write.append("metals")

        if "tform" not in newtipsy.star.keys():
            newtipsy.star._create_array("tform", zeros=True)
            write.append("tform")

        if "temp" in write:
            newtipsy.gas["temp"].units = "K"

        for k in "pos", "vel", "mass", "eps", "phi":
            if k in write:
                newtipsy[k].set_default_units(quiet=True)

        return newtipsy