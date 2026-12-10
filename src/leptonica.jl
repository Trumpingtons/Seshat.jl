# The parts of Leptonica 1.82.0 that Tesseract calls to prepare a line for its LSTM networks, ported for images of
# 8-bit grey (a matrix of UInt8, (width, height), as Leptonica's Pix of depth 8 lies in memory): the conversion of a
# colour image to grey (pixConvertRGBToLuminance) and pixScale, which scales by area mapping, linear interpolation or
# smoothing, by the scale factor, and sharpens the result by unsharp masking. Each computes as Leptonica's C does: its
# integer arithmetic, its Float32 and Float64 where C has them, its rounding and its edges.

"""The weights of red, green and blue in Leptonica's luminance, Float32 as in pix.h."""
const LEPT_WEIGHTS = (0.3f0, 0.5f0, 0.2f0)

"""
	lept_grey(image::Array{UInt8, 3}) -> Matrix{UInt8}

An image (bands, width, height) in grey as Leptonica makes it: one band as it is; three or four (the fourth, alpha,
left out) by pixConvertRGBToLuminance, 0.3 red, 0.5 green and 0.2 blue, rounded.
"""
function lept_grey(image::Array{UInt8, 3})
	bands, width, height = size(image)
	bands == 1 && return image[1, :, :]
	r, g, b = LEPT_WEIGHTS
	grey = Matrix{UInt8}(undef, width, height)
	@inbounds for y in 1:height, x in 1:width
		# rwt * r + gwt * g + bwt * b in Float32, then + 0.5 in Float64, truncated
		sum = r * Float32(image[1, x, y]) + g * Float32(image[2, x, y]) + b * Float32(image[3, x, y])
		grey[x, y] = UInt8(unsafe_trunc(Int32, Float64(sum) + 0.5))
	end
	grey
end

"""The size of a side scaled by `scale`, as Leptonica rounds it: (l_int32)(scale * (l_float32)n + 0.5)."""
lept_side(scale::Float32, n::Int) = unsafe_trunc(Int32, Float64(scale * Float32(n)) + 0.5)

"""
	lept_scale(pix::Matrix{UInt8}, scale::Float32) -> Matrix{UInt8}

`pix` scaled by `scale` in both directions as pixScale scales an image of 8-bit grey: a copy at 1; below 0.02 by
smoothing, below 0.7 by area mapping, else by linear interpolation; then sharpened by unsharp masking (a half width
of 1 and a fraction of 0.2 below 0.7, else 2 and 0.4) when the scale is above 0.2 and below 1.4.
"""
function lept_scale(pix::Matrix{UInt8}, scale::Float32)
	scale == 1f0 && return copy(pix)
	if scale < 0.7f0
		scaled = scale < 0.02f0 ? lept_scale_smooth(pix, scale) : lept_scale_area_map(pix, scale)
		return scale > 0.2f0 ? lept_unsharp(scaled, 1, 0.2f0) : scaled
	end
	scaled = lept_scale_linear(pix, scale)
	scale < 1.4f0 ? lept_unsharp(scaled, 2, 0.4f0) : scaled
end

# Area mapping (pixScaleAreaMap): each pixel of the result the mean of the source under it, to 1/16 of a pixel; by
# halving when the scale is 1/2, 1/4, 1/8 or 1/16
function lept_scale_area_map(pix::Matrix{UInt8}, scale::Float32)
	scale == 0.5f0 && return lept_halve(pix)
	scale == 0.25f0 && return lept_halve(lept_halve(pix))
	scale == 0.125f0 && return lept_halve(lept_halve(lept_halve(pix)))
	scale == 0.0625f0 && return lept_halve(lept_halve(lept_halve(lept_halve(pix))))
	ws, hs = size(pix)
	wd, hd = Int(lept_side(scale, ws)), Int(lept_side(scale, hs))
	(wd < 1 || hd < 1) && error("A line of $(ws) by $(hs) pixels is too small to scale by $(scale).")
	out = zeros(UInt8, wd, hd)
	# scx = 16. * (l_float32)ws / (l_float32)wd: in Float64, kept as Float32
	scx = Float32(16.0 * Float64(Float32(ws)) / Float64(Float32(wd)))
	scy = Float32(16.0 * Float64(Float32(hs)) / Float64(Float32(hd)))
	wm2, hm2 = ws - 2, hs - 2
	at(x, y) = Int(pix[x + 1, y + 1])
	@inbounds for i in 0:hd - 1
		yu = unsafe_trunc(Int32, scy * Float32(i))
		yl = unsafe_trunc(Int32, Float64(scy) * (i + 1.0))
		yup, yuf, ylp, ylf = yu >> 4, yu & 0x0f, yl >> 4, yl & 0x0f
		dely = ylp - yup
		for j in 0:wd - 1
			xu = unsafe_trunc(Int32, scx * Float32(j))
			xl = unsafe_trunc(Int32, Float64(scx) * (j + 1.0))
			xup, xuf, xlp, xlf = xu >> 4, xu & 0x0f, xl >> 4, xl & 0x0f
			delx = xlp - xup
			if xlp > wm2 || ylp > hm2
				out[j + 1, i + 1] = pix[xup + 1, yup + 1]
				continue
			end
			area = ((16 - xuf) + 16 * (delx - 1) + xlf) * ((16 - yuf) + 16 * (dely - 1) + ylf)
			v00 = (16 - xuf) * (16 - yuf) * at(xup, yup)
			v10 = xlf * (16 - yuf) * at(xlp, yup)
			v01 = (16 - xuf) * ylf * at(xup, yup + dely)
			v11 = xlf * ylf * at(xlp, yup + dely)
			vin = 0
			for k in 1:dely - 1, m in 1:delx - 1
				vin += 256 * at(xup + m, yup + k)
			end
			vmid = 0
			for k in 1:dely - 1
				vmid += (16 - xuf) * 16 * at(xup, yup + k)
			end
			for k in 1:dely - 1
				vmid += xlf * 16 * at(xlp, yup + k)
			end
			for m in 1:delx - 1
				vmid += 16 * (16 - yuf) * at(xup + m, yup)
			end
			for m in 1:delx - 1
				vmid += 16 * ylf * at(xup + m, yup + dely)
			end
			out[j + 1, i + 1] = UInt8((v00 + v01 + v10 + v11 + vin + vmid + 128) ÷ area)
		end
	end
	out
end

# pixScaleAreaMap2: each pixel the mean of a square of four, the remainder dropped
function lept_halve(pix::Matrix{UInt8})
	wd, hd = size(pix, 1) ÷ 2, size(pix, 2) ÷ 2
	out = Matrix{UInt8}(undef, wd, hd)
	@inbounds for i in 1:hd, j in 1:wd
		v = Int(pix[2j - 1, 2i - 1]) + Int(pix[2j, 2i - 1]) + Int(pix[2j - 1, 2i]) + Int(pix[2j, 2i])
		out[j, i] = UInt8(v >> 2)
	end
	out
end

# Linear interpolation (pixScaleGrayLI), to 1/16 of a pixel; by its own rules at a scale of 2 or 4
function lept_scale_linear(pix::Matrix{UInt8}, scale::Float32)
	scale == 2f0 && return lept_double(pix)
	scale == 4f0 && return lept_quadruple(pix)
	ws, hs = size(pix)
	wd, hd = Int(lept_side(scale, ws)), Int(lept_side(scale, hs))
	out = zeros(UInt8, wd, hd)
	scx = Float32(16.0 * Float64(Float32(ws)) / Float64(Float32(wd)))
	scy = Float32(16.0 * Float64(Float32(hs)) / Float64(Float32(hd)))
	wm2, hm2 = ws - 2, hs - 2
	@inbounds for i in 0:hd - 1
		ypm = unsafe_trunc(Int32, scy * Float32(i))
		yp, yf = Int(ypm >> 4), Int(ypm & 0x0f)
		for j in 0:wd - 1
			xpm = unsafe_trunc(Int32, scx * Float32(j))
			xp, xf = Int(xpm >> 4), Int(xpm & 0x0f)
			v00 = Int(pix[xp + 1, yp + 1])
			if xp > wm2 || yp > hm2
				if yp > hm2 && xp <= wm2
					v01 = v00
					v10 = Int(pix[xp + 2, yp + 1])
					v11 = v10
				elseif xp > wm2 && yp <= hm2
					v01 = Int(pix[xp + 1, yp + 2])
					v10 = v00
					v11 = v01
				else
					v10 = v01 = v11 = v00
				end
			else
				v10 = Int(pix[xp + 2, yp + 1])
				v01 = Int(pix[xp + 1, yp + 2])
				v11 = Int(pix[xp + 2, yp + 2])
			end
			total = (16 - xf) * (16 - yf) * v00 + (16 - xf) * yf * v01 + xf * (16 - yf) * v10 + xf * yf * v11
			out[j + 1, i + 1] = UInt8(((total + 128) ÷ 256) & 0xff)
		end
	end
	out
end

# pixScaleGray2xLI
function lept_double(pix::Matrix{UInt8})
	ws, hs = size(pix)
	out = Matrix{UInt8}(undef, 2ws, 2hs)
	s(x, y) = Int(pix[x, y])
	@inbounds for i in 1:hs
		last_row = i == hs
		for j in 1:ws
			last_column = j == ws
			s1 = s(j, i)
			s2 = last_column ? s1 : s(j + 1, i)
			s3 = last_row ? s1 : s(j, i + 1)
			s4 = last_row ? s2 : last_column ? s3 : s(j + 1, i + 1)
			out[2j - 1, 2i - 1] = s1
			out[2j, 2i - 1] = (s1 + s2) ÷ 2
			out[2j - 1, 2i] = (s1 + s3) ÷ 2
			out[2j, 2i] = last_row ? (s1 + s2) ÷ 2 : last_column ? (s1 + s3) ÷ 2 : (s1 + s2 + s3 + s4) ÷ 4
		end
	end
	out
end

# pixScaleGray4xLI: its sixteen pixels for each source pixel, by the weights of its code
function lept_quadruple(pix::Matrix{UInt8})
	ws, hs = size(pix)
	out = Matrix{UInt8}(undef, 4ws, 4hs)
	@inbounds for i in 1:hs, j in 1:ws
		last_row, last_column = i == hs, j == ws
		s1 = Int(pix[j, i])
		s2 = last_column ? s1 : Int(pix[j + 1, i])
		s3 = last_row ? s1 : Int(pix[j, i + 1])
		s4 = last_row || last_column ? 0 : Int(pix[j + 1, i + 1])
		x0, y0 = 4j - 3, 4i - 3
		if last_column && !last_row
			# The last column of a row but the last: each column of four the same
			for dx in 0:3
				out[x0 + dx, y0] = s1
				out[x0 + dx, y0 + 1] = (3s1 + s3) ÷ 4
				out[x0 + dx, y0 + 2] = (s1 + s3) ÷ 2
				out[x0 + dx, y0 + 3] = (s1 + 3s3) ÷ 4
			end
		elseif last_row
			# The last row: each row of four the same, along the row as d1 to d4
			for dy in 0:3
				out[x0, y0 + dy] = s1
				out[x0 + 1, y0 + dy] = last_column ? s1 : (3s1 + s2) ÷ 4
				out[x0 + 2, y0 + dy] = last_column ? s1 : (s1 + s2) ÷ 2
				out[x0 + 3, y0 + dy] = last_column ? s1 : (s1 + 3s2) ÷ 4
			end
		else
			s1t, s2t, s3t, s4t = 3s1, 3s2, 3s3, 3s4
			out[x0, y0] = s1
			out[x0 + 1, y0] = (s1t + s2) ÷ 4
			out[x0 + 2, y0] = (s1 + s2) ÷ 2
			out[x0 + 3, y0] = (s1 + s2t) ÷ 4
			out[x0, y0 + 1] = (s1t + s3) ÷ 4
			out[x0 + 1, y0 + 1] = (9s1 + s2t + s3t + s4) ÷ 16
			out[x0 + 2, y0 + 1] = (s1t + s2t + s3 + s4) ÷ 8
			out[x0 + 3, y0 + 1] = (s1t + 9s2 + s3 + s4t) ÷ 16
			out[x0, y0 + 2] = (s1 + s3) ÷ 2
			out[x0 + 1, y0 + 2] = (s1t + s2 + s3t + s4) ÷ 8
			out[x0 + 2, y0 + 2] = (s1 + s2 + s3 + s4) ÷ 4
			out[x0 + 3, y0 + 2] = (s1 + s2t + s3 + s4t) ÷ 8
			out[x0, y0 + 3] = (s1 + s3t) ÷ 4
			out[x0 + 1, y0 + 3] = (s1t + s2 + 9s3 + s4t) ÷ 16
			out[x0 + 2, y0 + 3] = (s1 + s2 + s3t + s4t) ÷ 8
			out[x0 + 3, y0 + 3] = (s1 + s2t + s3t + 9s4) ÷ 16
		end
	end
	out
end

# pixScaleSmooth: each pixel the mean of a square of the source, as wide as 1 / scale
function lept_scale_smooth(pix::Matrix{UInt8}, scale::Float32)
	ws, hs = size(pix)
	size_ = Float32(1.0 / Float64(scale))
	isize = min(10000, max(2, Int(unsafe_trunc(Int32, Float64(size_) + 0.5))))
	(ws < isize || hs < isize) && return fill(pix[ws ÷ 2 + 1, hs ÷ 2 + 1], 1, 1)
	wd, hd = max(1, Int(lept_side(scale, ws))), max(1, Int(lept_side(scale, hs)))
	out = zeros(UInt8, wd, hd)
	norm = Float32(1.0 / Float64(Float32(isize * isize)))
	wratio, hratio = Float32(ws) / Float32(wd), Float32(hs) / Float32(hd)
	@inbounds for i in 0:hd - 1
		row = min(Int(unsafe_trunc(Int32, hratio * Float32(i))), hs - isize)
		for j in 0:wd - 1
			column = min(Int(unsafe_trunc(Int32, wratio * Float32(j))), ws - isize)
			v = 0
			for m in 0:isize - 1, n in 0:isize - 1
				v += pix[column + n + 1, row + m + 1]
			end
			out[j + 1, i + 1] = UInt8(unsafe_trunc(Int32, Float32(v) * norm) & 0xff)
		end
	end
	out
end

# pixUnsharpMaskingGray2D, half width 1 or 2: the image plus `fraction` of its difference from the mean of the square
# around each pixel; the border as wide as the half width kept as it is
function lept_unsharp(pix::Matrix{UInt8}, half::Int, fraction::Float32)
	w, h = size(pix)
	out = copy(pix)
	# The sums along each row, in Float32 as Leptonica's FPix keeps them
	rows = zeros(Float32, w, h)
	@inbounds for i in 1:h, j in 1 + half:w - half
		v = 0f0
		for k in -half:half
			v += Float32(pix[j + k, i])
		end
		rows[j, i] = v
	end
	norm = Float32(half == 1 ? 1.0 / 9.0 : 1.0 / 25.0)
	@inbounds for i in 1 + half:h - half, j in 1 + half:w - half
		column = 0f0
		for k in -half:half
			column += rows[j, i + k]
		end
		val = norm * column
		s = Int32(pix[j, i])
		v = unsafe_trunc(Int32, Float64(Float32(s) + fraction * (Float32(s) - val)) + 0.5)
		out[j, i] = UInt8(clamp(v, 0, 255))
	end
	out
end
