# Keep local runs independent of any settings left by a GPU or precision study.
ENV["USE_GPU"] = "false"
ENV["USE_VISU"] = "false"
ENV["PRECISION"] = "Float64"
ENV["HIDE_COMM"] = "true"
ENV["PROFILE"] = "false"
