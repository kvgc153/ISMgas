import glob
from astropy.io import ascii, fits
import matplotlib.pyplot as plt 
import numpy as np
from numpy import exp, pi, sqrt
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate,medfilt
from scipy.interpolate import UnivariateSpline 
from lmfit import Model

from astropy.stats import SigmaClip
import astropy.units as u
from photutils.background import Background2D, MedianBackground
from ISMgas.visualization.fits import ScaleImage
from ISMgas.SupportingFunctions import load_pickle, interpolateData, save_as_pickle,bin_ndarray

def gaussian(x, amp, cen, wid):
    """1-d gaussian: gaussian(x, amp, cen, wid)"""
    return (amp / (sqrt(2*pi) * wid)) * exp(-(x-cen)**2 / (2*wid**2))



class mageRedux:
    def __init__(self, 
                 objid,  
                 stdstar,
                 folder ='',
                 extractWindow=[], 
                 dryrun = False

        ):
        
        #Init  standard star #
        # self.stdstarDict= {
        #     'ltt3864' : {'specFile': "standards/fltt3864.dat"} ## Insert others
        # }   
        # self.stdstar = stdstar
        # self.stdstarSpec = ascii.read(self.stdstarDict[self.stdstar]['specFile'], names=["wave", "FLAM16", "flux", "bins"])


        self.stdstarDictHighRes= {
            'ltt3864' : {'specFile': "nearby_supernova_project/LTT3864"}, 
            'AGK+81266':{'specFile': "nearby_supernova_project/AGK+81266"},
            'CD-32d9927':{'specFile': "nearby_supernova_project/CD-32d9927"},  
            'HD93521':{'specFile': "nearby_supernova_project/HD93521"},    
            'HR4963':{'specFile': "nearby_supernova_project/HR4963"},  
            'HR8634':{'specFile': "nearby_supernova_project/HR8634"},  

            'LTT1788':{'specFile': "nearby_supernova_project/LTT1788"},  
            'LTT9239':{'specFile': "nearby_supernova_project/LTT9239"},
            'BD+254655':{'specFile': "nearby_supernova_project/BD+254655" },
            'FEIGE110':{'specFile': "nearby_supernova_project/FEIGE110"},    
            'Hiltner600' :{'specFile': "nearby_supernova_project/Hiltner600"},
            'HR5501':{'specFile': "nearby_supernova_project/HR5501"},  
            'HR9087'  :{'specFile': "nearby_supernova_project/HR9087"}, 

            'LTT2415':{'specFile': "nearby_supernova_project/LTT2415"},  
            'LTT9491':{'specFile': "nearby_supernova_project/LTT9491"},
            'BD+284211':{'specFile': "nearby_supernova_project/BD+284211" },
            'FEIGE34':{'specFile': "nearby_supernova_project/FEIGE34"},     
            'HR1544':{'specFile': "nearby_supernova_project/HR1544"},     
            'HR718'  :{'specFile': "nearby_supernova_project/HR718"}, 
            'HZ21' :{'specFile': "nearby_supernova_project/HZ21"},    
            'LTT377':{'specFile': "nearby_supernova_project/LTT377"},   

            'NGC7293':{'specFile': "nearby_supernova_project/NGC7293"},
            'BD+332642':{'specFile': "nearby_supernova_project/BD+332642" },
            'FEIGE66' :{'specFile': "nearby_supernova_project/FEIGE66"},    
            'HR3454':{'specFile': "nearby_supernova_project/HR3454"},     
            'HR7596' :{'specFile': "nearby_supernova_project/HR7596"}, 
            'HZ44' :{'specFile': "nearby_supernova_project/HZ44"},    
            'LTT3864':{'specFile': "nearby_supernova_project/LTT3864"}, 
            'BD+75325' :{'specFile': "nearby_supernova_project/BD+75325" },
            'FEIGE67':{'specFile': "nearby_supernova_project/FEIGE67"},     
            'HR4468':{'specFile': "nearby_supernova_project/HR4468"},     
            'HR7950' :{'specFile': "nearby_supernova_project/HR7950"}, 
            'LTT1020':{'specFile': "nearby_supernova_project/LTT1020"},  
            'LTT6248':{'specFile': "nearby_supernova_project/LTT6248"},

        }   
        self.stdstar = stdstar
        self.stdstarSpec = ascii.read(self.stdstarDictHighRes[stdstar.upper()]['specFile'], names=["wave", "magAB", "bins"])
        self.dryrun = dryrun

        wave =  self.stdstarSpec["wave"] * u.AA 
        flux =  self.stdstarSpec['magAB']* u.ABmag
        flam16 = u.def_unit(
            'flam16', 1e-16 * u.erg / (u.s * u.cm**2 * u.AA)
        )
        flux = flux.to(
            flam16, equivalencies=u.spectral_density(wave)
        )
        self.stdstarSpec["FLAM16"] = flux

        #Smooth
        self.stdstarSpec['FLAM16'] = medfilt(self.stdstarSpec['FLAM16'], kernel_size=51)
        
        plt.plot(
            self.stdstarSpec['wave'],
            self.stdstarSpec['FLAM16'],
            color='black',
            drawstyle='steps-mid'
        )
        plt.xlabel(f"Wavelength ({wave.unit})")
        plt.ylabel(f"Flux ({flux.unit})")
        plt.title(stdstar)

        if(self.dryrun):
            self.objid = objid
            self.folder = folder

            self.files = glob.glob(self.folder + "*-0*sum.fits")
            self.extractWindowMin = 15
            self.extractWindowMax = 15

            self.extractAndPlot()
        else:
            self.objid = objid
            self.folder = folder

            self.files = glob.glob(self.folder + "*-0*sum.fits")
            self.extractWindowMin = extractWindow['min']
            self.extractWindowMax = extractWindow['max']

    def maskBadRegions(self,order,data,error,wave0):
        if(order==14):
            data = data[:,900:]
            error = error[:,900:]
            wave0 = wave0[900:] 

        if(order==13):
            data = data[:,400:]
            error = error[:,400:]
            wave0 = wave0[400:] 

        if(order==12):
            data = data[:,300:]
            error = error[:,300:]
            wave0 = wave0[300:]   

        if(order==11):
            data = data[:,250:]
            error = error[:,250:]
            wave0 = wave0[250:]   

        if(order==10):
            data = data[:,180:]
            error = error[:,180:]
            wave0 = wave0[180:]   

        if(order==9):
            data = data[:,180:]
            error = error[:,180:]
            wave0 = wave0[180:]   

        if(order==8):
            data = data[:,130:]
            error = error[:,130:]
            wave0 = wave0[130:]  

        if(order==7):
            data = data[:,70:]
            error = error[:,70:]
            wave0 = wave0[70:]   

        if(order==0):
            data = data[:,:800]
            error = error[:,:800]
            wave0 = wave0[:800]   

            
        return data,error,wave0 

    def objPosDefinition(self,stdstar=True,orders_for_profile=[]):
        if(stdstar):
            ORDER = []
            OBJPOS = []
            ## Define the trace ##
            for order,file in enumerate(sorted(self.files)):
                hdr0 = fits.getheader(file)
            
                ORDER.append(order)
                OBJPOS.append( hdr0['OBJPOS'])
            OBJPOS=np.asarray(OBJPOS)
            plt.figure(figsize=(4,4),dpi=150)
            plt.scatter(
                ORDER,
                OBJPOS,
                color='black'
            )
            plt.xlabel("Order")
            plt.ylabel("OBJPOS")
            plt.title("order v/s OBJPOS")

            ## Fit a straight line 
            def linear(x, m, b):
                return m*x + b

            x = np.asarray(ORDER)   
            y = OBJPOS 
            model = Model(linear)
            params = model.make_params(m=1, b=0)
            result = model.fit(y, params, x=x)

            slope = result.params['m'].value
            intercept = result.params['b'].value

            print(f"Slope = {slope:.4f}")
            print(f"Intercept = {intercept:.4f}")

            # Plot data and fit

            plt.plot(
                x,
                linear(x, result.params['m'].value, result.params['b'].value ),
                color='red'
            )
            plt.tight_layout()
            plt.savefig(f"{self.objid}_offsets.png")
            plt.show()

            save_as_pickle([ result.params['m'].value, result.params['b'].value], "standard_star_offsets.pkl")

            best_fit_offsets = linear(x, result.params['m'].value, result.params['b'].value )

            return best_fit_offsets

        else:
            #load stdstar
            stdstar_bestfit = load_pickle("standard_star_offsets.pkl")
            ORDER = []
            ORDEREVALUATE = []
            OBJPOS = []
            OBJPOSVALUE  = []
            ## Define the trace ##
            for order,file in enumerate(sorted(self.files)):
                hdr0 = fits.getheader(file)
                ORDEREVALUATE.append(order)
                OBJPOSVALUE.append(hdr0['OBJPOS'])

                if(order in orders_for_profile): ## Only fit the orders that the user requested
                    ORDER.append(order)
                    OBJPOS.append( hdr0['OBJPOS'])
            OBJPOS=np.asarray(OBJPOS)
            ORDEREVALUATE= np.asarray(ORDEREVALUATE)
            OBJPOSVALUE  = np.asarray(OBJPOSVALUE)
            plt.figure(figsize=(4,4),dpi=150)
            plt.scatter(
                ORDEREVALUATE,
                OBJPOSVALUE, ## only use the central orders for definition
                color='gray'
            )
            plt.scatter(
                ORDER,
                OBJPOS, ## only use the central orders for definition
                color='black'
            )

            plt.xlabel("Order")
            plt.ylabel("OBJPOS")
            plt.title("order v/s OBJPOS")

            ## Fit a straight line 
            def linear(x, m, b):
                return m*x + b

            x = np.asarray(ORDER)   
            y = OBJPOS 

            model = Model(linear)
            params = model.make_params(m=1, b=0)
            result = model.fit(y, params, x=x)

            slope = result.params['m'].value
            intercept = result.params['b'].value

            print(f"Slope = {slope:.4f}")
            print(f"Intercept = {intercept:.4f}")


    
            # Plot data and fit
            x = ORDEREVALUATE
            plt.plot(
                x,
                linear(x, result.params['m'].value, result.params['b'].value ),
                color='black',
                ls='--'
            )

            ## overlay standard star
            plt.plot(
                x,
                linear(x, stdstar_bestfit[0], stdstar_bestfit[1] ),
                color='red'
            )
            plt.plot(
                x,
                linear(x, -stdstar_bestfit[0], stdstar_bestfit[1] ),
                color='red',
                ls='--'
            )
            plt.tight_layout()
            plt.savefig(f"{self.objid}_offsets.png")
            plt.show()

            best_fit_offsets = linear(x, result.params['m'].value, result.params['b'].value )
            print([round(best_fit_offsets[i]) for i in range(len(best_fit_offsets))])
            return best_fit_offsets

    def dataloaderOrder(self,filename,order):
        hdr0 = fits.getheader(filename)
        data = fits.getdata(filename)
        error = fits.getdata(filename.replace("sum.fits", "sumsig.fits"))
        wave0 = (np.arange(hdr0['NAXIS1']) - hdr0['CRPIX1'] + 1) * hdr0['CD1_1'] + hdr0['CRVAL1']

        data,error,wave0 = self.maskBadRegions(order, data,error,wave0)

        return data,error,wave0,hdr0

    def fitCubicPoly(self, idxs, offsets, n_iterations=1, known_coeffs=None):
        """
        Fit a cubic polynomial.

        If known_coeffs are provided, keep the cubic coefficients fixed
        and fit only the constant offset.
        """

        idxs = np.asarray(idxs)
        offsets = np.asarray(offsets)

        if known_coeffs is not None:
            # Known cubic coefficients: a, b, c
            a, b, c = known_coeffs

            # Fit only the constant offset
            d = np.mean(offsets - (a * idxs**3 + b * idxs**2 + c * idxs))

            coeffs = np.array([a, b, c, d])
            poly = np.poly1d(coeffs)

            return poly, coeffs

        # Otherwise, perform the original cubic fit
        deg = 3
        best_error = np.inf
        best_poly = None
        best_coeffs = None

        for _ in range(n_iterations):

            sample_idx = np.random.choice(
                len(idxs), size=int(0.8 * len(idxs)), replace=False
            )

            coeffs = np.polyfit(idxs[sample_idx], offsets[sample_idx], deg)
            poly = np.poly1d(coeffs)

            residuals = offsets - poly(idxs)
            error = np.sum(residuals**2)

            if error < best_error:
                best_error = error
                best_coeffs = coeffs
                best_poly = poly

        return best_poly, best_coeffs


    def extractAndPlot(self, 
                       plotting=True, 
                       standardstar=False, 
                       fluxcalibrate=False, 
                       clip_threshold=0.4, 
                       crr_spatialprofile=False, 
                       subtract_bias=False,
                       objpos = [],
                       checkobjpos = False,
                       scaleError = 1, 
                       orders_for_profile = [5,6,7,8,9,10],
                       boxcar=True, 
                       debug=False,
        ):
    
        extracted_spectra = {}
        objid = self.objid

        trace2D_DB = {}
        if(checkobjpos):
            if(len(objpos)==0):
                bestfit_objpos = self.objPosDefinition(stdstar=standardstar, orders_for_profile=orders_for_profile)
            return 0

        else:
            if(len(objpos)==0):
                bestfit_objpos = self.objPosDefinition(stdstar=standardstar, orders_for_profile=orders_for_profile)

            else:
                print("Using user defined objpos")
                bestfit_objpos = objpos
        ## Define the trace ##
        for order,file in enumerate(sorted(self.files)):
            data,error,wave0,hdr0 = self.dataloaderOrder(file,order)

            if(debug):
                plt.figure(figsize=(12,12))
                ScaleImage(data).plot()
                plt.gca().set_aspect(aspect=12)
                plt.show()
            
    
            data_mask = (data==0) ## This traces how the slit changes along the dispersion direction
            data_mask.astype(int)
            trace2D = data*0
                
            #########################################################
            ### Step-1 : Establish the object trace across orders ###
            #########################################################

            # objposOrder = hdr0['OBJPOS']
            objposOrder = bestfit_objpos[order]

            offsets = []
            for idx in range(data.shape[1]):
                offset = 0 
            
                dataTop = data_mask[:round(objposOrder), idx] 
                dataBottom = data_mask[round(objposOrder):, idx]
        
                offsetTop = np.nansum(dataTop,axis=0) ## in pixels
                offsetBottom = np.nansum(dataBottom,axis=0) ## in pixels
    
                offsets.append(round(objposOrder) + offsetTop- offsetBottom)
                trace2D[
                    round(objposOrder)- self.extractWindowMin + (offsetTop- offsetBottom): round(objposOrder)+ self.extractWindowMax+1 + (offsetTop- offsetBottom),
                    idx
                    ] =1 
    
            idxs = list(range(data.shape[1])) 

            if(standardstar):
                poly,coeffs = self.fitCubicPoly(idxs,offsets,n_iterations=100)
                ## Save the coeffcients
                save_as_pickle(coeffs,f"ststar_poly_fitparams_{order}.pkl")

            else: 
                coeffs = load_pickle(f"ststar_poly_fitparams_{order}.pkl")
                poly,coeffs = self.fitCubicPoly(idxs,offsets,n_iterations=100, known_coeffs=coeffs[:3])



            # evaluate on dense grid
            idxs = list(range(data.shape[1])) 
            offsets_fit = poly(idxs)
            ## extracted trace
            trace2D = data*0


            for idx in range(data.shape[1]):
                data_extract = data[:,idx].copy()
                idx_extract = np.asarray(list(range(len(data_extract))))

                ## Clean 
                mask = ~np.isnan(data_extract)
                data_extract = data_extract[mask]
                idx_extract  = idx_extract[mask]

                trace2D[
                    round(offsets_fit[idx]) - self.extractWindowMin: 
                    round(offsets_fit[idx]) + self.extractWindowMax+1,
                    idx] =1 
    
            if(debug):
                plt.figure(figsize=(12,12))
                ScaleImage(data).plot() 
                plt.imshow(trace2D, origin='lower', cmap = 'rainbow', alpha = 0.3)       
                plt.gca().set_aspect(aspect=12)
                plt.scatter(idxs, offsets, marker='^')
                plt.plot(idxs, offsets_fit, color='red', lw=3)
                plt.show()
    
                plt.figure(figsize=(12,12))
                ScaleImage(data).plot()
                plt.imshow(trace2D, origin='lower', cmap = 'rainbow', alpha = 0.3)       
                plt.gca().set_aspect(aspect=12)
                plt.show()

            trace2D_DB[order] = trace2D

        ##############################################
        ### Step-2 : Get spatial profile of target ###
        ##############################################
    
        plt.figure(figsize=(6,6))
        profile_collapsed = []
        slitPositions = []
        for order,file in enumerate(sorted(self.files)):
            if(order in orders_for_profile):
                data,error,wave0,hdr0 = self.dataloaderOrder(file,order)

                objposOrder = bestfit_objpos[order]

                trace2D = trace2D_DB[order]
                spatial_profile = np.zeros((self.extractWindowMax+ self.extractWindowMin + 1 ,data.shape[1]))*np.nan

                ## Only choose the central region for defining the trace 
                for idx in range(data.shape[1]):
                    if((idx>300) & (idx<data.shape[1]-300)):
                        foo = trace2D[:,idx] * data[:,idx]
                        mask = (trace2D[:,idx] >0)

                        foo_trace = foo[mask]
                        try:
                            spatial_profile[:,idx] = foo_trace
                        except ValueError as e:
                            pass ## Not all pixels will have same shape due to rounding errors from fitting the profile. This is fine as long as there are enough pixels which there should be 
            
                profile_collapse = np.nansum(np.asarray(spatial_profile),axis=1)
                profile_collapse /= np.nanmax(profile_collapse,axis=0)
                profile_collapsed.append(profile_collapse)

                slitPosition = np.asarray(list(range(len(profile_collapse)))) 
                slitPositions.append(slitPosition)
                plt.plot(
                    slitPosition,
                    profile_collapse,
                    drawstyle='steps-mid',
                    lw=2,
                    label=order
                )
        obj_spatial_profile = np.nanmean(np.asarray(profile_collapsed), axis=0)
        obj_spatial_profile_smooth = gaussian_filter(obj_spatial_profile, sigma=0.5)

        slitPosition_mean = np.nanmean(np.asarray(slitPositions), axis=0)
        plt.plot(
            slitPosition_mean,
            obj_spatial_profile,
            color='black',
            drawstyle='steps-mid',
            lw=3,
            label='final profile'
        )

        obj_spatial_profile = obj_spatial_profile - np.nanmin(obj_spatial_profile_smooth)
        obj_spatial_profile_smooth =  obj_spatial_profile_smooth - np.nanmin(obj_spatial_profile_smooth)

        obj_spatial_profile[obj_spatial_profile<0] = 0
        # obj_spatial_profile /= np.nanmax(obj_spatial_profile) ## renormalize
        lowerlimit = np.nanmax(obj_spatial_profile)*0.1

        obj_spatial_profile_save = obj_spatial_profile.copy()
        if(boxcar):
            obj_spatial_profile[(obj_spatial_profile_smooth > lowerlimit)] = 1
            obj_spatial_profile[obj_spatial_profile<1] = 0 


        plt.plot(
            slitPosition_mean,
            obj_spatial_profile,
            color='cyan',
            drawstyle='steps-mid',
            lw=3,
            label='final profile corrected'
                )
        plt.title("Spatial profile of trace")
        plt.legend()
        plt.tight_layout()
        plt.show()


        plt.figure(figsize=(15,15))
        for order,file in enumerate(sorted(self.files)):
            plt.subplot(4,4,order+1)
            data,error,wave0,hdr0 = self.dataloaderOrder(file,order)

            objposOrder = bestfit_objpos[order]

            trace2D = trace2D_DB[order]
            spatial_profile = np.zeros((self.extractWindowMax+ self.extractWindowMin + 1 ,data.shape[1]))*np.nan

            ## Only choose the central region for defining the trace 
            for idx in range(data.shape[1]):
                if((idx>300) & (idx<data.shape[1]-300)):
                    foo = trace2D[:,idx] * data[:,idx]
                    mask = (trace2D[:,idx] >0)

                    foo_trace = foo[mask]
                    try:
                        spatial_profile[:,idx] = foo_trace
                    except ValueError as e:
                        pass ## Not all pixels will have same shape due to rounding errors from fitting the profile. This is fine as long as there are enough pixels which there should be 

            profile_collapse = np.nansum(np.asarray(spatial_profile),axis=1)
            profile_collapse /= np.nanmax(profile_collapse,axis=0)

            slitPosition = np.asarray(list(range(len(profile_collapse)))) 

           
            plt.plot(
                slitPosition,
                profile_collapse,
                drawstyle='steps-mid',
                color='orange',
                lw=3,
                label=order
            )
            plt.plot(
                slitPosition_mean,
                obj_spatial_profile_save,
                color='black',
                drawstyle='steps-mid',
                lw=3,
                label='final profile'
            )

            plt.plot(
                slitPosition_mean,
                obj_spatial_profile,
                color='cyan',
                drawstyle='steps-mid',
                lw=3,
                label='final profile corrected'
                    )
            plt.title("Order-" + str(order))
        plt.suptitle("Spatial profile of trace")
        plt.tight_layout()
        plt.show()

        if(self.dryrun):
            return 0

        #####################################################
        ### Step-3: Optimal or boxcar extraction of trace ###
        #####################################################
        extracted_spectra = {}
        objid = self.objid
        trace2D_DB = {}

        ## Define the trace ##
        for order,file in enumerate(sorted(self.files)):
            data,error,wave0,hdr0 = self.dataloaderOrder(file,order)
            data_mask = (data==0) ## This traces how the slit changes along the dispersion direction
            data_mask.astype(int)
            trace2D = data*0
            
            ## First pass at getting the offsets
            offsets = []
            idxs = []

            if(crr_spatialprofile):
                ## First pass at getting the offsets
                offsets = []
                idxs = []
                data_traceextract = gaussian_filter(data, sigma=(0,4)) ## Smooth along the dispersion direction to reduce noise
            
                for idx in range(data.shape[1]):
                    ## Cross correlate the spatial profile with the data to get the offset
                    data_traceextract[:2,:] = np.nan ## Avoid edge effects from the cross correlation
                    data_traceextract[-2:,:] = np.nan
                    foo = correlate(data_traceextract[:,idx], obj_spatial_profile, mode='same')
                    offset = np.nanargmax(foo)
                    offsets.append(offset)
                    idxs.append(idx)
                    
            else:
                # objposOrder = hdr0['OBJPOS']
                objposOrder = bestfit_objpos[order]

                for idx in range(data.shape[1]):
                    offset = 0 
                
                    dataTop = data_mask[:round(objposOrder), idx] 
                    dataBottom = data_mask[round(objposOrder):, idx]
            
                    offsetTop = np.nansum(dataTop,axis=0) ## in pixels
                    offsetBottom = np.nansum(dataBottom,axis=0) ## in pixels
        
                    offsets.append(round(objposOrder) + offsetTop- offsetBottom)
                    idxs.append(idx)

      
            idxs = np.asarray(idxs)
            offsets = np.asarray(offsets)

            # plt.figure()
            # ScaleImage(data).plot() 
            # plt.gca().set_aspect(aspect=12)
            # plt.scatter(
            #     idxs,
            #     offsets,
            #     color='black'
            # )
            if(standardstar):
                poly,coeffs = self.fitCubicPoly(idxs,offsets,n_iterations=100)
                ## Save the coeffcients
                save_as_pickle(coeffs,f"ststar_poly_fitparams_{order}.pkl")

            else: 
                coeffs = load_pickle(f"ststar_poly_fitparams_{order}.pkl")
                poly,coeffs = self.fitCubicPoly(idxs,offsets,n_iterations=100, known_coeffs=coeffs[:3])
                if((order==0) ): ##The reddest order usually renders a bad fit for this so we have to manually fix this 
                    coeffs_new = [coeffs[0],coeffs[1],coeffs[2],objposOrder ]
                    poly = np.poly1d(coeffs_new)
                    poly,coeffs = poly,coeffs_new

            # evaluate on dense grid
            idxs = list(range(data.shape[1]))
            offsets_fit = poly(idxs)
            # plt.scatter(
            #     idxs,
            #     offsets_fit,
            #     color='red'
            # )
            # plt.show()
            # plt.close()
            ## Final form of the extracted trace
            trace2D = data*0

            for idx in range(data.shape[1]):
                data_extract = data[:,idx].copy()
                idx_extract = np.asarray(list(range(len(data_extract))))

                ## Clean 
                mask = ~np.isnan(data_extract)
                data_extract = data_extract[mask]
                idx_extract  = idx_extract[mask]

        
                if((offsets_fit[idx] - self.extractWindowMin)<0):
                    offsets_fit[idx] = 0
                else:    
                    ## Deal with fractional pixel offsets 
                    x = np.arange(obj_spatial_profile.shape[0])
                    y = obj_spatial_profile

                    ## Interpolate to a finer grid to get the fractional pixel offsets -- similar to how we deal with for NIRES and KCWI
                    scale_factor = 25
                    xnew = np.arange(0, len(x)-1+1/scale_factor, 1/scale_factor)
                    y_interp = interpolateData(x=x, y=y, xnew=xnew)

                    ## Roll the interpolated profile to the offset
                    roll_offset = int((offsets_fit[idx] - round(offsets_fit[idx])) * scale_factor)
                    y_interp_roll = np.roll(y_interp, roll_offset)

                    ## Interpolate back to the original grid - OLD
                    # y_interp_back = interpolateData(x=xnew, y=y_interp_roll, xnew=x)
           
                    ## Integrate over each original pixel
                    y_interp_back = np.array([
                        np.sum(y_interp_roll[i*scale_factor:(i+1)*scale_factor]) / scale_factor
                        for i in range(len(x))
                    ])
                    # print(len(y_interp_back), np.shape(trace2D), round(offsets_fit[idx]) - self.extractWindowMin, round(offsets_fit[idx]) + self.extractWindowMax+1,idx)
                    trace2D[
                        round(offsets_fit[idx]) - self.extractWindowMin: 
                        round(offsets_fit[idx]) + self.extractWindowMax+1,
                        idx] = y_interp_back 

            trace2D_DB[order] = trace2D
            if(subtract_bias):
                # The background in each order is typically non-zero so we need to reove this excess such that the sky is ~0.
                # This is just a simple background subtract i.e., a single value. However it does vary spatially which we are not correcting.
                trace2DSky = -trace2D.copy() + 1
                trace2DSky[trace2DSky==0] = np.nan
                data_sky = data*trace2DSky
                data_sky[data_sky==0] = np.nan 
                data_sky_median = np.nanmedian(data_sky.flatten())
                print("Median sky background is ", data_sky_median)
                data = data - data_sky_median
                ##################################################

            ## Extract spectra
            extractWave = wave0
            extractSpec = np.nansum(data*trace2D, axis=0) 
            extractErr  = scaleError* np.sqrt(np.nansum((error**2)*trace2D, axis=0)) # in quadrature
            extractSNR = extractSpec/extractErr## SNR

        
            if(plotting):

                plt.figure(figsize=(12,12))

                plt.subplot(5,1,1)
                ScaleImage(data).plot()
                plt.imshow(trace2D, origin='lower', cmap = 'rainbow', alpha = 0.3)       
                plt.gca().set_aspect(aspect=12)

                plt.tight_layout()

                plt.subplot(5,1,2)
                ScaleImage(data).plot()
                plt.gca().set_aspect(aspect=12)
                
                plt.tight_layout()

                plt.subplot(5,1,3)

                plt.plot(
                    extractWave,
                    extractSpec,
                    color='black',
                    drawstyle='steps-mid'
                )
                plt.fill_between(
                    extractWave,
                    extractSpec - extractErr * 1,
                    extractSpec + extractErr * 1,
                    alpha       = 0.25,
                    color='gray'
                )
                plt.ylim([0,None])
                plt.xlim([wave0[0], wave0[-1]])
                plt.tight_layout()

                plt.subplot(5,1,4)

                plt.plot(
                    extractWave,
                    extractSpec/medfilt(extractSpec, kernel_size=501),
                    color='black',
                    drawstyle='steps-mid'
                )
                plt.ylim([0,2])
                plt.xlim([wave0[0], wave0[-1]])
                plt.title("Normalized spectrum")
                plt.tight_layout()

                plt.subplot(5,1,5)

                plt.plot(
                    extractWave,
                    extractSNR,
                    color='black',
                    drawstyle='steps-mid'
                )
                plt.ylim([0,None])
                plt.xlim([wave0[0], wave0[-1]])
                plt.title("SNR" + f"(Median = {round(np.nanmedian(extractSNR))})")
                plt.tight_layout()

                plt.savefig(self.objid + "_order_" + str(order) + ".png", dpi=300)

    
            if(standardstar):
                fooWave = extractWave
                fooFlux  = extractSpec
                fooError = extractErr
    
                from scipy.interpolate import interp1d
                ## Flux calibrate
                f = interp1d(self.stdstarSpec['wave'], self.stdstarSpec['FLAM16'], fill_value='extrapolate')
                interpolate_flux = f(fooWave)


                
                extractSpec = gaussian_filter(fooFlux, sigma=100)

                ## Clip the sensitivity function at the edges 
                threshold = clip_threshold # 20% of peak flux

                mask_thresh = extractSpec < threshold * np.nanmax(extractSpec)

                extractWave[mask_thresh] = np.nan
                extractSpec[mask_thresh] = np.nan
                extractErr[mask_thresh] = np.nan


                plt.plot(
                        extractWave,
                        extractSpec,
                        color='red',
                        drawstyle='steps-mid'
                    )
                
                if(fluxcalibrate):
                    extracted_spectra[order]={
                        'wave': extractWave,
                        'flux': extractSpec, 
                        'error':  extractErr,
                        'sensitivity': interpolate_flux/extractSpec
                    }

                else:
                    extracted_spectra[order]={
                        'wave': extractWave,
                        'flux': extractSpec, 
                        'error':  extractErr,
                        'sensitivity': 1/extractSpec
                    }
            
            else:
                
                extracted_spectra[order]= {
                    'wave': extractWave,
                    'flux': extractSpec,
                    'error' : extractErr
                }

            plt.show()
        
        # Save the extracted spectra 
        save_as_pickle(extracted_spectra, objid + "_extracted.pkl")
    
    def correctSensitivity(self,plotting=True, faintTarget=False):
        """
        Given a object extracted and a standard star extracted pickle files, 
        flux calibrate the data.
        """
        object_spec = load_pickle(self.objid + "_extracted.pkl")
        standard_spec = load_pickle(self.stdstar + "_extracted.pkl")
    
        corrected_spec = {}
    
        common_orders = set(object_spec.keys()) & set(standard_spec.keys())
        
        if(plotting):
            plt.figure(figsize=(12,5))
            for order in sorted(common_orders):
                std_wave = standard_spec[order]["wave"]
                std_flux = standard_spec[order]["flux"]
                std_inv_sensitivity = standard_spec[order]["sensitivity"]
                plt.plot(std_wave, 1/std_inv_sensitivity)

            plt.ylim([0,None])
    
        for order in sorted(common_orders):
    
            # Object
            obj_wave = object_spec[order]["wave"]
            obj_flux = object_spec[order]["flux"]
            obj_error = object_spec[order]["error"]
    
            # Standard
            std_wave = standard_spec[order]["wave"]
            std_flux = standard_spec[order]["flux"]
            std_inv_sensitivity = standard_spec[order]["sensitivity"]
                    
            # Determine overlapping wavelength range
            mask = (
                (obj_wave >= np.nanmin(std_wave)) &
                (obj_wave <= np.nanmax(std_wave))
            )
            obj_wave = obj_wave[mask]
            obj_flux = obj_flux[mask]
            obj_error = obj_error[mask]


            std_invsens_interp = interpolateData(x=std_wave,y=std_inv_sensitivity,xnew=obj_wave)
                        
            corrected_flux = obj_flux * std_invsens_interp
            scale_error = (1/std_invsens_interp) * (1/gaussian_filter(obj_flux, sigma=100))
            scale_error /= np.nanmean(scale_error) ## normalize 
            corrected_error = obj_error * std_invsens_interp * (1/scale_error)**2 ## This should scale the error where the edges have higher error
            # corrected_error = obj_error * std_invsens_interp
            
            if(faintTarget):
                ## Correct for any large scale variation -- this might arise for faint sources where the flux drops much faster
                ## Or targets observed with differerent airmasses or slit losses. We will not try to account for all of those 
                ## Instead this approach aims to account for all of that.
                obj_flux_smooth = gaussian_filter(corrected_flux, sigma=100)

                start = np.nanmedian(obj_flux_smooth[:30])
                end   = np.nanmedian(obj_flux_smooth[-30:])
                wavstart = obj_wave[0]
                wavend = obj_wave[-1]
                # Calculate slope and bias
                slope = (end - start) / (wavend - wavstart)
                bias = start - slope * wavstart

                # Fit a straight line
                obj_flux_fit = slope * obj_wave + bias


                # obj_flux_smooth /= np.nanmedian(corrected_flux)
                corrected_flux /= obj_flux_smooth
                corrected_flux *= obj_flux_fit

                corrected_error /= obj_flux_smooth
                corrected_error *= obj_flux_fit

            

            if(plotting):
                plt.figure(figsize=(12,7))
                plt.plot(
                    obj_wave,
                    corrected_flux,
                    color='black',
                    drawstyle='steps-mid'
                )
                plt.fill_between(
                    obj_wave,
                    corrected_flux - corrected_error * 1,
                    corrected_flux + corrected_error * 1,
                    alpha       = 0.25,
                    color='gray'
                )
                plt.ylim([0,None])
                plt.xlim([obj_wave[0], obj_wave[-1]])

            corrected_spec[order] = {
                "wave": obj_wave,
                "flux": corrected_flux,
                "error":corrected_error,
                "inv_sensitivity": std_invsens_interp,
            }


        # Save 
        save_as_pickle(corrected_spec, self.objid + "_extracted_sc.pkl")
        if(plotting):
            # Plot for user 
            ylim_max = []
            foo=load_pickle(self.objid + "_extracted_sc.pkl")
            plt.figure(figsize=(15,5))
            for key in foo.keys():
                plt.plot(
                    foo[key]['wave'],
                    medfilt(foo[key]['flux'],kernel_size=5),
                )
                if(int(key)>3):
                    ylim_max.append(np.nanmax(medfilt(foo[key]['flux'],kernel_size=5)))
            plt.ylim([0,np.nanmedian(np.asarray(ylim_max))])
            plt.xlim([3500,9000])
            plt.tight_layout()
            plt.savefig(self.objid+"_allorders.png")
            plt.show()
        
    def combine_echelle_orders(self,
                            wave_grid=None,
                            min_weight=0,
                            combine_method='weighted'):
        """
        This code block is inspired from IFAF's scombine
        """
        orders = load_pickle(self.objid + "_extracted_sc.pkl")

        if wave_grid is None:
            dw = np.min([
                np.nanmedian(np.diff(order['wave']))
                for order in orders.values()
            ])

            wmin = min(np.nanmin(order['wave']) for order in orders.values())
            wmax = max(np.nanmax(order['wave']) for order in orders.values())

            wave_grid = np.arange(wmin, wmax + dw, dw)

        # ----------------------------------------------------------
        # Arrays used for combination
        # ----------------------------------------------------------
        numerator = np.zeros_like(wave_grid, dtype=float)
        denominator = np.zeros_like(wave_grid, dtype=float)

        # For simple average
        flux_sum = np.zeros_like(wave_grid, dtype=float)
        flux_count = np.zeros_like(wave_grid, dtype=int)
        # ----------------------------------------------------------
        # Combine orders
        # ----------------------------------------------------------
        for order in orders.values():

            wave = order['wave']
            flux = order['flux']
            err = order['error']

            mask = (
                np.isfinite(wave) &
                np.isfinite(flux) &
                np.isfinite(err) &
                (err > 0)
            )

            if np.sum(mask) < 2:
                continue

            wave = wave[mask]
            flux = flux[mask]
            err = err[mask]

            # ------------------------------------------------------
            # Interpolate onto common wavelength grid
            # ------------------------------------------------------
            flux_i = np.interp(
                wave_grid, wave, flux,
                left=np.nan, right=np.nan
            )

            err_i = np.interp(
                wave_grid, wave, err,
                left=np.nan, right=np.nan
            )

            # ------------------------------------------------------
            # Simple average
            # ------------------------------------------------------
            if combine_method.lower() in ['average', 'mean', 'simple']:

                good = (
                    np.isfinite(flux_i) &
                    np.isfinite(err_i) &
                    (err_i > 0)
                )

                flux_sum[good] += flux_i[good]
                flux_count[good] += 1

            # ------------------------------------------------------
            # Weighted average -- IRAF/scombine-like
            # ------------------------------------------------------
            elif combine_method.lower() in ['weighted', 'ivar']:

                weight = 1.0 / err_i**2

                weight[~np.isfinite(weight)] = 0
                weight[weight < min_weight] = 0

                good = np.isfinite(flux_i) & (weight > 0)

                numerator[good] += flux_i[good] * weight[good]
                denominator[good] += weight[good]

            else:
                raise ValueError(
                    "combine_method must be 'average' or 'weighted'"
                )

        # ----------------------------------------------------------
        # Construct combined spectrum
        # ----------------------------------------------------------
        combined_flux = np.full_like(wave_grid, np.nan)
        combined_err = np.full_like(wave_grid, np.nan)

        if combine_method.lower() in ['average', 'mean', 'simple']:

            good = flux_count > 0

            combined_flux[good] = (
                flux_sum[good] / flux_count[good]
            )

            # Error on the mean.
            #
            # Since each order has its own error, propagate the
            # individual errors rather than assuming identical errors.
            #
            # This requires another pass through the orders.
            error_sum = np.zeros_like(wave_grid, dtype=float)

            for order in orders.values():

                wave = order['wave']
                flux = order['flux']
                err = order['error']

                mask = (
                    np.isfinite(wave) &
                    np.isfinite(flux) &
                    np.isfinite(err) &
                    (err > 0)
                )

                if np.sum(mask) < 2:
                    continue

                wave = wave[mask]
                flux = flux[mask]
                err = err[mask]

                flux_i = np.interp(
                    wave_grid, wave, flux,
                    left=np.nan, right=np.nan
                )

                err_i = np.interp(
                    wave_grid, wave, err,
                    left=np.nan, right=np.nan
                )

                good = (
                    np.isfinite(flux_i) &
                    np.isfinite(err_i) &
                    (err_i > 0)
                )

                error_sum[good] += err_i[good]**2

                [good] = (
                np.sqrt(error_sum[good]) / flux_count[good]
            )

        elif combine_method.lower() in ['weighted', 'ivar']:

            good = denominator > 0

            combined_flux[good] = (
                numerator[good] / denominator[good]
            )

            combined_err[good] = np.sqrt(
                1.0 / denominator[good]
            )

        extracted_spec = {
            'wave': wave_grid,
            'flux': combined_flux,
            'error': combined_err
        }

        save_as_pickle(
            extracted_spec,
            self.objid + "_extracted_sc_ec.pkl"
        )

        return wave_grid, combined_flux, combined_err, denominator
