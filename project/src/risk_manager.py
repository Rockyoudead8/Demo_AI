from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# SRS Ref: FR9 - Risk Management
# SRS Ref: Section 3.7 - Risk Management Module


@dataclass
class RiskConfig:
    stop_loss_pct: float = 0.05
    max_drawdown_pct: float = 0.15
    position_limit_fraction: float = 0.10


class RiskManager:
    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg
        self.entry_price: Optional[float] = None
        self.peak_portfolio: Optional[float] = None

    def on_position_open(self, entry_price: float) -> None:
        self.entry_price = float(entry_price)

    def on_position_close(self) -> None:
        self.entry_price = None

    def update_peak(self, portfolio_value: float) -> None:
        pv = float(portfolio_value)
        if self.peak_portfolio is None:
            self.peak_portfolio = pv
        else:
            self.peak_portfolio = max(self.peak_portfolio, pv)

    def check(
        self,
        current_price: float,
        portfolio_value: float,
        position_value: float,
        cash: float,
    ) -> Optional[str]:
        """Return an intervention string or None.

        Possible interventions:
        - FORCE_SELL
        - STOP_TRADING
        - BLOCK_BUY
        """

        self.update_peak(portfolio_value)

        if self.entry_price is not None:
            loss_pct = (self.entry_price - float(current_price)) / max(self.entry_price, 1e-9)
            if loss_pct >= self.cfg.stop_loss_pct:
                return "FORCE_SELL"

        if self.peak_portfolio is not None and self.peak_portfolio > 0:
            drawdown = (self.peak_portfolio - float(portfolio_value)) / self.peak_portfolio
            if drawdown >= self.cfg.max_drawdown_pct:
                return "STOP_TRADING"

        # Position limit: position value <= position_limit_fraction * portfolio_value
        if portfolio_value > 0:
            if float(position_value) > self.cfg.position_limit_fraction * float(portfolio_value):
                return "BLOCK_BUY"

        return None

