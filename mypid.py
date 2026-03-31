from . import BaseController
import numpy as np
import math


class Controller(BaseController):
    def __init__(self):
        self.p = 0.1924
        self.i = 0.1007
        self.kd = 0.21
        self.kdd = 0.12
        self.k_dv = 0.019
        self.lat_accl_factor = 8.1982
        self.min_scaling_v = 23.0476  # min speed used for velocity scaling
        self.ff_limit = 2.1871  # max strength of the feedforward
        self.lat_cutoff = 0.5683
        self.lat_slope = 0.1987  # basically a decay rate
        self.aego_scale = 0.03845  # low factor better than 0
        self.error_integral = 0.0
        self.prev_error = 0.0
        self.prev_prev_error = 0.0
        self.call_count = 0

    def update(self, target_lataccel, current_lataccel, state, future_plan):
        self.call_count += 1
        if self.call_count <= 80:
            return 0.0

        speed_factor = self.min_scaling_v / max(state.v_ego,30)  # Clamp low speeds; at high speeds (>30), factor shrinks toward 0
        dynamic_decay = -0.602 * speed_factor  # Shrinking factor makes the decay less negative (closer to 0)

        weights = np.exp(dynamic_decay * np.arange(len(future_plan.lataccel)))  # Create exponential curve. Less negative decay = flatter curve
        weights /= weights.sum()  # Normalize to 1.0; flatter curve gives distant future a higher weight
        preview_target = np.dot(future_plan.lataccel, weights)  # Compress the future array into a single "Ghost Target"

        blended_target = 0.35 * target_lataccel + 0.65 * preview_target  # Blend immediate reality (35%) with ghost reality (65%)


        error = blended_target - current_lataccel

        self.error_integral = 0.9957 * self.error_integral + error   # integral with a slight leak to prevent windup
        self.error_integral = np.clip(self.error_integral, -10, 10)

        v = max(self.min_scaling_v, state.v_ego)

        if len(future_plan.lataccel) > 1:
            d_target = future_plan.lataccel[0] - target_lataccel
            dd_target = future_plan.lataccel[1] - 2 * future_plan.lataccel[0] + target_lataccel

            d_cmd = (self.kd * 11.2 / v) * d_target * 1.4 # hand tuned
            dd_cmd = (self.kdd * 11.2 / v) * dd_target * 1.4
        else:
            d_cmd = 0.0
            dd_cmd = 0.0

        steer_accel_needed = blended_target - state.roll_lataccel
        raw_ff_cmd = (steer_accel_needed * self.lat_accl_factor / v) + d_cmd + dd_cmd
        ff = self.ff_limit * math.tanh(raw_ff_cmd / 1.9) # scores better than 2.0

        # anticipate speed changes
        if len(future_plan.v_ego) > 5:
            future_v = np.array(future_plan.v_ego[:20])
            v_weights = np.exp(-0.3 * np.arange(len(future_v)))
            v_weights /= v_weights.sum()
            expected_v = np.dot(future_v, v_weights)
            v_anticipation = -self.k_dv * (expected_v - state.v_ego) * target_lataccel
        else:
            v_anticipation = 0.0


        p_adj = self.p - abs(state.a_ego) * self.aego_scale  # adjust P based on how hard we are accelerating/braking
        pid_factor = min(1.0, 1.0 - (abs(target_lataccel) - self.lat_cutoff) * self.lat_slope)  # scale down PID to keep things smooth
        pid_factor = max(0.32, pid_factor)

        if abs(error) < 0.03:
            shaped = error # save the lattcel score
        else:
            shaped = np.sign(error) * (abs(error) ** 1.03) # prevent jerk

        pid = (p_adj * shaped + self.i * self.error_integral) * pid_factor


        roll_ff = 0.005 * state.roll_lataccel  # road roll compensation
        if len(future_plan.roll_lataccel) > 3:
            roll_anticipation = 0.2 * (np.mean(future_plan.roll_lataccel[:5]) - state.roll_lataccel) # roll anticipation simple formula
        else:
            roll_anticipation = 0.0

        self.prev_prev_error = self.prev_error
        self.prev_error = error

        final_output = ff + pid + roll_ff + roll_anticipation + v_anticipation
        offset = 0.002 * math.tanh(blended_target * 3.0) # improves score, likely one side bias

        return final_output - offset
