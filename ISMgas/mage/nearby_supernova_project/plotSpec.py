import glob
from astropy.io import ascii 
import matplotlib.pyplot as plt 
stdstars = {
            'ltt3864' : {'specFile': "LTT3864"}, 
            'AGK+81266':{'specFile': "AGK+81266"},
            'CD-32d9927':{'specFile': "CD-32d9927"},  
            'HD93521':{'specFile': "HD93521"},    
            'HR4963':{'specFile': "HR4963"},  
            'HR8634':{'specFile': "HR8634"},  

            'LTT1788':{'specFile': "LTT1788"},  
            'LTT9239':{'specFile': "LTT9239"},
            'BD+254655':{'specFile': "BD+254655" },
            'FEIGE110':{'specFile': "FEIGE110"},    
            'Hiltner600' :{'specFile': "Hiltner600"},
            'HR5501':{'specFile': "HR5501"},  
            'HR9087'  :{'specFile': "HR9087"}, 

            'LTT2415':{'specFile': "LTT2415"},  
            'LTT9491':{'specFile': "LTT9491"},
            'BD+284211':{'specFile': "BD+284211" },
            'FEIGE34':{'specFile': "FEIGE34"},     
            'HR1544':{'specFile': "HR1544"},     
            'HR718'  :{'specFile': "HR718"}, 
            'HZ21' :{'specFile': "HZ21"},    
            'LTT377':{'specFile': "LTT377"},   

            'NGC7293':{'specFile': "NGC7293"},
            'BD+332642':{'specFile': "BD+332642" },
            'FEIGE66' :{'specFile': "FEIGE66"},    
            'HR3454':{'specFile': "HR3454"},     
            'HR7596' :{'specFile': "HR7596"}, 
            'HZ44' :{'specFile': "HZ44"},    
            'LTT3864':{'specFile': "LTT3864"}, 
            'BD+75325' :{'specFile': "BD+75325" },
            'FEIGE67':{'specFile': "FEIGE67"},     
            'HR4468':{'specFile': "HR4468"},     
            'HR7950' :{'specFile': "HR7950"}, 
            'LTT1020':{'specFile': "LTT1020"},  
            'LTT6248':{'specFile': "LTT6248"},

        }   

for star in stdstars.keys():
    t = ascii.read(stdstars[star]['specFile'], names=["wave", "FLAM16", "bins"])
    plt.figure(figsize=(12,8),dpi=200)
    plt.plot(
        t['wave'],
        t["FLAM16"],
        color='black'
    )
    plt.tight_layout()
    plt.savefig(star+".png")
    plt.close()
