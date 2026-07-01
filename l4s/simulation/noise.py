import numpy as np
import healpy as hp
from pixell import enmap
from pixell.reproject import map2healpix
from typing import Dict, Optional, Any, Union, List, Tuple
from so_models_v3 import SO_Noise_Calculator_Public_v3_1_1 as so_models

from l4s.mpi import mpi
from l4s.utils import Logger, change_coord

#atm_noise or atm_corr, same for the noise map as well

def NoiseSpectra(sensitivity_mode, fsky, lmax, atm_noise, telescope, survey_year=5):
    match telescope:
        case "LAT":
            teles = so_models.SOLatV3point1(sensitivity_mode, el=50,survey_years=survey_year)
        case "SAT":
            teles = so_models.SOSatV3point1(sensitivity_mode, survey_years=survey_year)
    
    
    corr_pairs = [(0,1),(2,3),(4,5)]
    
    ell, N_ell_LA_T_full,N_ell_LA_P_full = teles.get_noise_curves(fsky, lmax, 1, full_covar=True, deconv_beam=False)
    del N_ell_LA_T_full
    bands = teles.get_bands().astype(int)
    Nbands = len(bands)
    N_ell_LA_P  = N_ell_LA_P_full[range(Nbands),range(Nbands)] #type: ignore
    N_ell_LA_Px = [N_ell_LA_P_full[i,j] for i,j in corr_pairs] #type: ignore
    Nell_dict = {}
    Nell_dict["ell"] = ell
    if atm_noise:
        for i in range(3):
            for j in range(3):
                if j < 2:
                    Nell_dict[f"{bands[i*2+j]}"] = N_ell_LA_P[i*2+j]
                else:
                    k = i*2+j
                    Nell_dict[f"{bands[k-2]}x{bands[k-1]}"] = N_ell_LA_Px[i]
    else:
        WN = np.radians(teles.get_white_noise(fsky)**.5*np.sqrt(2) / 60)**2
        for i in range(Nbands):
            Nell_dict[f"{bands[i]}"] = WN[i]*np.ones_like(ell)


    return Nell_dict


class Noise:

    def __init__(self, 
                 nside: int, 
                 fsky: float,
                 telescope: str,
                 atm_noise: bool = False, 
                 nsplits: int = 0,
                 verbose: bool = True,
                 survey_year: int = 5,
                 ) -> None:
        """
        Initializes the Noise class for generating noise maps with or without atmospheric noise.

        Parameters:
        nside (int): HEALPix resolution parameter.
        atm_noise (bool, optional): If True, includes atmospheric noise. Defaults to False.
        nhits (bool, optional): If True, includes hit count map. Defaults to False.
        nsplits (int, optional): Number of data splits to consider. Defaults to 2.
        """
        self.nside            = nside
        self.lmax             = 3 * nside - 1
        self.sensitivity_mode = 2
        self.atm_noise        = atm_noise
        self.nsplits          = nsplits
        self.telescope = telescope
        self.Nell             = NoiseSpectra(self.sensitivity_mode, fsky, self.lmax, self.atm_noise, telescope, survey_year=survey_year)
        self.logger           = Logger(self.__class__.__name__, verbose)
        self.__nseeds__ = {
            1: np.arange(7777, 7777 + 1000),
            2: np.arange(9999, 9999 + 1000),
        }
        if self.nsplits > 0:
            raise NotImplementedError
        


    @property
    def rand_alm(self) -> np.ndarray:
        """
        Generates random spherical harmonic coefficients (alm) with a specified power spectrum.

        Returns:
        np.ndarray: A complex array of spherical harmonic coefficients.
        """
        cl = np.repeat(1.0e3, self.lmax + 1)
        return hp.almxfl(hp.synalm(cl, lmax=self.lmax, new=True), 1 / np.sqrt(cl))

    @property
    def cholesky_matrix_elements(
        self,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Computes the Cholesky matrix elements for the noise model.

        Returns:
        Tuple of nine np.ndarray elements representing the Cholesky matrix components.
        """
        L11     = np.zeros(self.lmax, dtype=float)
        L11[2:] = np.sqrt(self.Nell["27"])
        L21     = np.zeros(self.lmax, dtype=float)
        L21[2:] = self.Nell["27x39"] / np.sqrt(self.Nell["27"])
        L22     = np.zeros(self.lmax, dtype=float)
        L22[2:] = np.sqrt(
            (self.Nell["27"] * self.Nell["39"] - self.Nell["27x39"] ** 2)
            / self.Nell["27"]
        )

        L33     = np.zeros(self.lmax, dtype=float)
        L33[2:] = np.sqrt(self.Nell["93"])
        L43     = np.zeros(self.lmax, dtype=float)
        L43[2:] = self.Nell["93x145"] / np.sqrt(self.Nell["93"])
        L44     = np.zeros(self.lmax, dtype=float)
        L44[2:] = np.sqrt(
            (self.Nell["93"] * self.Nell["145"] - self.Nell["93x145"] ** 2)
            / self.Nell["93"]
        )

        L55     = np.zeros(self.lmax, dtype=float)
        L55[2:] = np.sqrt(self.Nell["225"])
        L65     = np.zeros(self.lmax, dtype=float)
        L65[2:] = self.Nell["225x280"] / np.sqrt(self.Nell["225"])
        L66     = np.zeros(self.lmax, dtype=float)
        L66[2:] = np.sqrt(
            (self.Nell["225"] * self.Nell["280"] - self.Nell["225x280"] ** 2)
            / self.Nell["225"]
        )

        return L11, L21, L22, L33, L43, L44, L55, L65, L66


    def __white_noise__(self, band):
        n = hp.synfast(np.concatenate((np.zeros(2), self.Nell[band])), self.nside, lmax=self.lmax, pixwin=False)
        return n
        
    
    def white_noise_maps_freq(self, freq: str) -> np.ndarray:
        """
        Generates white noise maps for a specific frequency band.

        Returns:
        np.ndarray: An array of white noise maps for the specified frequency band.
        """
        if '-' in freq:
            band = freq.split('-')[0]
        else:
            band = freq
        n = self.__white_noise__(band)
        return n
    
    def atm_noise_maps_freq(self, idx: int, freq: str) -> np.ndarray:
        """
        Generates atmospheric noise maps using Cholesky decomposition.

        Returns:
        np.ndarray: An array of atmospheric noise maps for different frequency bands.
        """
        L11, L21, L22, L33, L43, L44, L55, L65, L66 = self.cholesky_matrix_elements 
        if '-' in freq:
            f = freq.split('-')[0]
            split = int(freq.split('-')[-1])
        else:
            f = freq
            split = 1

        def noise_map(Alm,L):
            nlm = hp.almxfl(Alm, L)
            n = hp.alm2map(nlm, self.nside, pixwin=False)
            return n
        def noise_map_cross(Alm1,Alm2,L1,L2):
            nlm = hp.almxfl(Alm1, L1) + hp.almxfl(Alm2, L2)
            n = hp.alm2map(nlm, self.nside, pixwin=False)
            return n
        
        if f == '27':
            np.random.seed(self.__nseeds__[split][idx])
            alm = self.rand_alm
            return noise_map(alm, L11)
        elif f == '39':
            np.random.seed(self.__nseeds__[split][idx])
            alm = self.rand_alm
            np.random.seed(self.__nseeds__[split][idx]+1)
            blm = self.rand_alm
            return noise_map_cross(alm,blm,L21,L22)
        elif f == '93':
            np.random.seed(self.__nseeds__[split][idx]+2)
            clm = self.rand_alm
            return noise_map(clm,L33)
        elif f == '145':
            np.random.seed(self.__nseeds__[split][idx]+2)
            clm = self.rand_alm
            np.random.seed(self.__nseeds__[split][idx]+3)
            dlm = self.rand_alm
            return noise_map_cross(clm,dlm,L43,L44)
        elif f == '225':
            np.random.seed(self.__nseeds__[split][idx]+4)
            elm = self.rand_alm
            return noise_map(elm,L55)
        elif f == '280':
            np.random.seed(self.__nseeds__[split][idx]+4)
            elm = self.rand_alm
            np.random.seed(self.__nseeds__[split][idx]+5)
            flm = self.rand_alm
            return noise_map_cross(elm,flm,L65,L66)
        else:
            raise ValueError(f"Invalid frequency band: {f}", "Choose from '27', '39', '93', '145', '225', '280'.")
            
    
    def noiseQU_freq(self, idx: int, freq: str) -> np.ndarray:
        """
        Generates Q and U polarization noise maps for a specific frequency band.

        Returns:
        np.ndarray: An array of Q and U noise maps for the specified frequency band.
        """
        if self.atm_noise:
            q = self.atm_noise_maps_freq(idx, freq)
            u = q
        else:
            q = self.white_noise_maps_freq(freq)
            u = q

        return np.array([q, u])
    

    def noiseTQU_freq(self, idx: int, freq: str) -> np.ndarray:
        """
        Generates Q and U polarization noise maps for a specific frequency band.

        Returns:
        np.ndarray: An array of Q and U noise maps for the specified frequency band.
        """
        if self.atm_noise:
            q = self.atm_noise_maps_freq(idx, freq)
            u = q
        else:
            q = self.white_noise_maps_freq(freq)
            u = q

        return np.array([q*0, q, u])
    

        

        
        