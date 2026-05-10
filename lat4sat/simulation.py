"""Sky simulation utilities for CMB, foregrounds, and instrument noise."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Union
import hashlib
from urllib.request import urlretrieve

import healpy as hp
import numpy as np
from tqdm.auto import tqdm


LAT_FREQS = np.array(["27", "39", "93", "145", "225", "280"])
SAT_FREQS = np.array(["27", "39", "93", "145", "225", "280"])
FREQS_TUBE = np.array(["L","L","M","M","H","H"])

LAT_FWHM_ARCMIN = np.array([7.4, 5.1, 2.2, 1.4, 1.0, 0.9])
SAT_FWHM_ARCMIN = np.array([91.0, 63.0, 30.0, 17.0, 11.0, 9.0])
SAT_BINARY_MASK_URL = "https://github.com/antolonappan/cobi/releases/download/1.0/binary_SAT_mask_N1024.fits"


def _ensure_dir(path: Union[str, Path]) -> Path:
	out = Path(path)
	out.mkdir(parents=True, exist_ok=True)
	return out


def _stable_seed(*parts: object) -> int:
	payload = "::".join(str(p) for p in parts).encode("utf-8")
	digest = hashlib.sha256(payload).digest()
	return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _draw_unit_alm(lmax: int, seed: int) -> np.ndarray:
	cl = np.full(lmax + 1, 1.0e3, dtype=float)
	np.random.seed(seed)
	return hp.almxfl(hp.synalm(cl, lmax=lmax, new=True), 1.0 / np.sqrt(cl))


def get_QUs_comb(
	latmaps: Union[np.ndarray, Dict[str, np.ndarray]],
	satmaps: Union[np.ndarray, Dict[str, np.ndarray]],
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
	"""Append LAT-selected maps first, then SAT-selected maps.

	Supports outputs from ``Skymap.get_QUs`` in either:
	- array mode: shape (nfreq, 2, npix)
	- dict mode: keys ``cmb``, ``fg``, ``noise``, ``total`` each with shape (nfreq, 2, npix)
	"""
	if isinstance(latmaps, dict) and isinstance(satmaps, dict):
		if set(latmaps.keys()) != set(satmaps.keys()):
			raise ValueError("latmaps and satmaps dict keys must match")
		return {
			key: np.concatenate([np.asarray(latmaps[key]), np.asarray(satmaps[key])], axis=0)
			for key in latmaps
		}

	if isinstance(latmaps, np.ndarray) and isinstance(satmaps, np.ndarray):
		if latmaps.ndim != satmaps.ndim:
			raise ValueError("latmaps and satmaps arrays must have the same number of dimensions")
		if latmaps.ndim < 2:
			raise ValueError("Expected arrays with at least 2 dimensions, e.g. (nfreq, 2, npix)")
		if latmaps.shape[1:] != satmaps.shape[1:]:
			raise ValueError("latmaps and satmaps must match in all dimensions except the frequency axis")
		return np.concatenate([latmaps, satmaps], axis=0)

	raise TypeError("latmaps and satmaps must both be numpy arrays or both be dicts")


def get_sat_binary_mask(
	libdir: Union[str, Path],
	nside: int,
	url: str = SAT_BINARY_MASK_URL,
	overwrite: bool = False,
) -> Path:
	"""Download the SAT binary mask and save a version at the requested nside."""
	if nside <= 0:
		raise ValueError("nside must be a positive integer")

	libdir = _ensure_dir(libdir)
	outpath = libdir / f"binary_SAT_mask_N{int(nside)}.fits"
	if outpath.exists() and not overwrite:
		return outpath

	srcpath = libdir / "binary_SAT_mask_N1024.fits"
	if (not srcpath.exists()) or overwrite:
		urlretrieve(url, srcpath)

	mask = hp.read_map(srcpath, dtype=float)
	if hp.get_nside(mask) != int(nside):
		mask = hp.ud_grade(mask, nside_out=int(nside), order_in="RING", order_out="RING", power=0)

	mask = (mask > 0.5).astype(np.float64)
	hp.write_map(outpath, mask, dtype=np.float64, overwrite=True)
	return outpath


class CMBspectra:
	"""Compute and cache CMB spectra with configurable tensor-to-scalar ratio r."""
	DEFAULT_BASE_LMAX = 3000

	def __init__(self, libdir: Union[str, Path], r: float = 0.0) -> None:
		self.libdir = _ensure_dir(libdir)
		self.r = float(r)

	def _base_cache_file(self, lmax: int) -> Path:
		return self.libdir / f"cmb_base_lmax{lmax}.npz"

	def _compute_base(self, lmax: int) -> Dict[str, np.ndarray]:
		try:
			import camb
		except ImportError as exc:
			raise ImportError(
				"camb is required for CMBspectra. Install with: pip install camb"
			) from exc

		pars = camb.CAMBparams()
		pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122)
		pars.WantTensors = True
		pars.InitPower.set_params(As=2.1e-9, ns=0.965, r=1.0)
		pars.set_for_lmax(lmax, lens_potential_accuracy=1)

		results = camb.get_results(pars)
		cls = results.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=True)

		scalar = cls["lensed_scalar"]
		tensor = cls["tensor"]
		ell = np.arange(scalar.shape[0])

		base = {
			"ell": ell,
			"TT": scalar[:, 0],
			"EE": scalar[:, 1],
			"BB_lens": scalar[:, 2],
			"TE": scalar[:, 3],
			"BB_r1": tensor[:, 2],
		}
		np.savez_compressed(self._base_cache_file(lmax), **base)
		return base

	def _load_base(self, lmax: int) -> Dict[str, np.ndarray]:
		fpath = self._base_cache_file(lmax)
		if not fpath.exists():
			return self._compute_base(lmax)
		d = np.load(fpath)
		return {k: d[k] for k in d.files}

	def _trim_base(self, base: Dict[str, np.ndarray], lmax: int) -> Dict[str, np.ndarray]:
		if lmax >= len(base["ell"]):
			return base
		sl = slice(0, lmax + 1)
		return {
			"ell": base["ell"][sl],
			"TT": base["TT"][sl],
			"EE": base["EE"][sl],
			"BB_lens": base["BB_lens"][sl],
			"TE": base["TE"][sl],
			"BB_r1": base["BB_r1"][sl],
		}

	def get_spectra(
		self,
		lmax: int,
		return_type: Literal["dict", "array", "synfast"] = "dict",
	) -> Union[Dict[str, np.ndarray], np.ndarray]:
		if lmax < 2:
			raise ValueError("lmax must be >= 2")

		# Keep a high-fidelity baseline cache at lmax=3000 and trim for lower requests.
		cache_lmax = self.DEFAULT_BASE_LMAX if lmax <= self.DEFAULT_BASE_LMAX else lmax
		base = self._load_base(cache_lmax)
		base = self._trim_base(base, lmax)

		if self.r > 0:
			bb = base["BB_lens"] + self.r * base["BB_r1"]
		else:
			bb = base["BB_lens"]

		spectra = {
			"ell": base["ell"],
			"TT": base["TT"],
			"EE": base["EE"],
			"BB": bb,
			"TE": base["TE"],
		}

		if return_type == "dict":
			return spectra
		if return_type in {"array", "synfast"}:
			return np.asarray([spectra["TT"], spectra["EE"], spectra["BB"], spectra["TE"]])
		raise ValueError("return_type must be one of: 'dict', 'array', 'synfast'")


class CMBmap:
	"""Generate CMB Q/U maps with deterministic realization per index."""

	def __init__(self, nside: int, r: float, libdir: Optional[Union[str, Path]] = None) -> None:
		self.nside = int(nside)
		self.lmax = 3 * self.nside - 1
		cache_root = Path(libdir) if libdir is not None else Path.home() / ".cache" / "lat4sat"
		self.cmbspectra = CMBspectra(cache_root / "cmb_spectra", r=r)

	def get_QU(self, idx: int) -> np.ndarray:
		cls = self.cmbspectra.get_spectra(self.lmax, return_type="synfast")
		seed = _stable_seed("cmb", self.nside, idx)
		np.random.seed(seed)
		maps = hp.synfast(cls, self.nside, lmax=self.lmax, new=True, pol=True)
		return np.asarray([maps[1], maps[2]])


class FGmap:
	"""Foreground map generator based on PySM presets, with per-band caching."""

	def __init__(
		self,
		libdir: Union[str, Path],
		nside: int,
		string: Sequence[str] = ("d1", "s1"),
	) -> None:
		self.libdir = _ensure_dir(libdir)
		self.nside = int(nside)
		self.components = tuple(string)

		try:
			import pysm3
			import pysm3.units as u
		except ImportError as exc:
			raise ImportError(
				"FGmap requires pysm3. Install with: pip install pysm3"
			) from exc

		self._pysm3 = pysm3
		self._u = u
		self._sky = pysm3.Sky(nside=self.nside, preset_strings=list(self.components))

	def _cache_file(self, band: str) -> Path:
		tag = "-".join(self.components)
		return self.libdir / f"fg_nside{self.nside}_{tag}_{band}GHz.fits"

	def _simulate_band(self, band: str) -> np.ndarray:
		freq = float(band)
		emission = self._sky.get_emission(freq * self._u.GHz)

		if hasattr(emission, "to_value"):
			try:
				arr = np.asarray(
					emission.to_value(
						self._u.uK_CMB,
						equivalencies=self._u.cmb_equivalencies(freq * self._u.GHz),
					)
				)
			except Exception:
				arr = np.asarray(emission.value)
		else:
			arr = np.asarray(emission)

		return np.asarray([arr[1], arr[2]], dtype=float)

	def get_QU(self, band: str) -> np.ndarray:
		band = str(int(float(band)))
		fpath = self._cache_file(band)
		if fpath.exists():
			return np.asarray(hp.read_map(fpath, field=(0, 1)))

		qu = self._simulate_band(band)
		hp.write_map(fpath, qu, dtype=np.float64, overwrite=True)
		return qu


def _noise_spectra(
	sensitivity_mode: str,
	lmax: int,
	telescope: str,
) -> Dict[str, np.ndarray]:
	try:
		from so_models_v3 import SO_Noise_Calculator_Public_v3_1_2 as so_models
	except ImportError as exc:
		raise ImportError(
			"so_models_v3 is required for NOISEmap. Install so_noise_models/so_models_v3 package."
		) from exc

	if telescope == "LAT":
		fsky = 0.61
		teles = so_models.SOLatV3point1(
			sensitivity_mode=sensitivity_mode,
			N_tubes=[1 * 1.8, 4 * 3, 2 * 3],
			survey_efficiency=0.2,
		)
	elif telescope == "SAT":
		fsky = 0.1
		teles = so_models.SOSatV3point1(
			sensitivity_mode=sensitivity_mode,
			N_tubes=[8.0, 36.5, 10.0],
			survey_years=1.0,
			one_over_f_mode=1,
			survey_efficiency=0.2,
		)
	else:
		raise ValueError("telescope must be either 'LAT' or 'SAT'")

	ell, _, nell_p_full = teles.get_noise_curves(
		fsky,
		lmax,
		1,
		full_covar=True,
		deconv_beam=False,
	)

	bands = teles.get_bands().astype(int)
	nbands = len(bands)
	nell_diag = nell_p_full[range(nbands), range(nbands)]

	out: Dict[str, np.ndarray] = {"ell": ell}
	for i in range(nbands):
		out[f"{bands[i]}"] = nell_diag[i]

	return out


class NOISEmap:
	"""Instrumental Q/U noise map simulator for SO LAT/SAT noise curves."""

	def __init__(
		self,
		tel: str,
		nside: int,
		sensitivity: str = "baseline",
	) -> None:
		self.tel = tel.upper()
		self.nside = int(nside)
		self.lmax = 3 * self.nside - 1
		self.sensitivity = sensitivity

		self.nell = _noise_spectra(
			sensitivity_mode=self.sensitivity,
			lmax=self.lmax,
			telescope=self.tel,
		)

	def _noise_band(self, band: str, idx: int, pol: str) -> np.ndarray:
		band = str(int(float(band)))
		if band not in {"27", "39", "93", "145", "225", "280"}:
			raise ValueError("band must be one of: 27, 39, 93, 145, 225, 280")
		cl = np.zeros(self.lmax + 1, dtype=float)
		ell = np.asarray(self.nell["ell"], dtype=int)
		nell = np.asarray(self.nell[band], dtype=float)
		valid = (ell >= 0) & (ell <= self.lmax)
		cl[ell[valid]] = nell[valid]
		cl[:2] = 0.0
		np.random.seed(_stable_seed("noise", self.tel, self.nside, band, idx, pol))
		return hp.synfast(cl, self.nside, lmax=self.lmax, pixwin=False)

	def get_QU(self, band: str, idx: int) -> np.ndarray:
		q = self._noise_band(band, idx, pol="Q")
		u = self._noise_band(band, idx, pol="U")
		return np.asarray([q, u])


@dataclass
class Skymap:
	"""Combined CMB + foreground + noise Q/U simulation helper."""

	libdir: Union[str, Path]
	tel: str
	nside: int
	r: float
	fg_string: Sequence[str] = ("d1", "s1")
	sensitivity: str = "baseline"

	def __post_init__(self) -> None:
		root = _ensure_dir(self.libdir)
		self.tel = self.tel.upper()
		self.nside = int(self.nside)

		if self.tel == "LAT":
			self.freqs = LAT_FREQS
			self.fwhm = LAT_FWHM_ARCMIN
		elif self.tel == "SAT":
			self.freqs = SAT_FREQS
			self.fwhm = SAT_FWHM_ARCMIN
		else:
			raise ValueError("tel must be either 'LAT' or 'SAT'")

		self.cmb = CMBmap(self.nside, self.r, libdir=root / "cmb")
		self.fg = FGmap(root / "fg", self.nside, string=self.fg_string)
		self.noise = NOISEmap(
			tel=self.tel,
			nside=self.nside,
			sensitivity=self.sensitivity,
		)

	def _fwhm_rad(self, band: str) -> float:
		band = str(int(float(band)))
		idx = int(np.where(self.freqs == band)[0][0])
		return np.radians(self.fwhm[idx] / 60.0)

	def get_QU(
		self,
		band: str,
		idx: int,
		return_type: Literal["array", "dict"] = "array",
		apply_beam: bool = True,
	) -> Union[np.ndarray, Dict[str, np.ndarray]]:
		cmb_qu = self.cmb.get_QU(idx)
		fg_qu = self.fg.get_QU(band)
		noise_qu = self.noise.get_QU(band, idx)
		signal_qu = cmb_qu + fg_qu
		total_qu = signal_qu + noise_qu
		cmb_out = cmb_qu
		fg_out = fg_qu

		if apply_beam:
			fwhm = self._fwhm_rad(band)
			cmb_out = np.asarray(
				[
					hp.smoothing(cmb_out[0], fwhm=fwhm),
					hp.smoothing(cmb_out[1], fwhm=fwhm),
				]
			)
			fg_out = np.asarray(
				[
					hp.smoothing(fg_out[0], fwhm=fwhm),
					hp.smoothing(fg_out[1], fwhm=fwhm),
				]
			)
			signal_qu = np.asarray(
				[
					hp.smoothing(signal_qu[0], fwhm=fwhm),
					hp.smoothing(signal_qu[1], fwhm=fwhm),
				]
			)
			total_qu = signal_qu + noise_qu

		if return_type == "array":
			return total_qu
		if return_type == "dict":
			return {
				"cmb": cmb_out,
				"fg": fg_out,
				"noise": noise_qu,
				"total": total_qu,
			}
		raise ValueError("return_type must be 'array' or 'dict'")

	def get_QUs(
		self,
		idx: int,
		return_type: Literal["array", "dict"] = "array",
		apply_beam: bool = True,
		select: str = "LMH",
	) -> Union[np.ndarray, Dict[str, np.ndarray]]:
		select = select.upper()
		if not select:
			raise ValueError("select must be a non-empty combination of 'L', 'M', 'H'")
		if any(ch not in {"L", "M", "H"} for ch in select):
			raise ValueError("select must only contain characters from 'L', 'M', 'H'")

		bands = [
			str(freq)
			for freq, tube in zip(self.freqs, FREQS_TUBE)
			if tube in set(select)
		]
		if not bands:
			raise ValueError("No frequency bands selected. Check 'select' argument.")

		if return_type == "dict":
			per_band = [
				self.get_QU(
					band=band,
					idx=idx,
					return_type="dict",
					apply_beam=apply_beam,
				)
				for band in tqdm(bands, desc="Generating Q/U maps", leave=False)
			]
			return {
				"cmb": np.asarray([item["cmb"] for item in per_band]),
				"fg": np.asarray([item["fg"] for item in per_band]),
				"noise": np.asarray([item["noise"] for item in per_band]),
				"total": np.asarray([item["total"] for item in per_band]),
			}

		maps = [
			self.get_QU(
				band=band,
				idx=idx,
				return_type="array",
				apply_beam=apply_beam,
			)
			for band in tqdm(bands, desc="Generating Q/U maps", leave=False)
		]
		return np.asarray(maps)
