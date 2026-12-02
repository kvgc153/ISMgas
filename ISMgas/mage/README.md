
## Steps for reduction 

```python
folder = '../agel142719_pa1/'
objid  = "agel142719_pa1"

obj = mageRedux(
    objid = objid,
    folder = folder,
    extractWindow = {'min': 4, 'max':6},
    stdstar='ltt3864'
)

obj.extractAndPlot() ## Extracts spectra from each echelle order

obj.correctSensitivity() ## Flux calibration 

combined =  obj.combine_echelle_orders() ## OPTIONAL:  Combines the echelles orders into a 1D spectra - great for quick look + basic analysis

```


### CarPy instructions (for lensed galaxies)

```shell
magedb -d MagE_may192026/

magesetup -db MagE_may182026MAGE.db -slitfnkey orderdefinition -blueflatkey blueflat -redflatkey redflat -lampkey arclamp -ignore test -all -2D  -noslitfn 

# Reduce calibration files individually
cd lamp/
make >& lamp.log
cd ../blueflat/
make >& blueflat.log
cd ../redflat/
make >& redflat.log
cd ../flat/
make >& flat.log
cd ../slit/
make >& slit.log

# Now move on reducing your targets 
cd ltt3864/
make >& ltt3865.log


```
