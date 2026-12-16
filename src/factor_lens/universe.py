"""Curated AI-infrastructure basket candidates and membership rules."""

BASKET_MEMBERS = {
    "compute_chips": ["NVDA", "AMD", "AVGO", "MRVL", "MU", "ARM"],
    "semiconductor_supply_chain": ["TSM", "ASML", "AMAT", "LRCX", "KLAC"],
    "network_servers": ["ANET", "CRDO", "COHR", "CIEN", "DELL", "HPE", "SMCI", "CLS"],
    "hyperscalers": ["MSFT", "AMZN", "GOOGL", "META", "ORCL"],
    "ai_software": ["PLTR", "NOW", "CRM", "ADBE", "SNOW"],
    "datacenter_real_estate": ["EQIX", "DLR", "IRM"],
    "neocloud_hosting": ["CRWV", "NBIS", "APLD"],
    "power_generation": ["CEG", "VST", "NRG", "TLN"],
    "grid_electrical": ["ETN", "PWR", "HUBB", "GEV", "POWL", "NVT", "AMSC", "ABB"],
    "cooling": ["VRT", "MOD", "TT", "CARR"],
    "nuclear_supply_chain": ["CCJ", "UEC", "LEU", "BWXT"],
    "advanced_nuclear": ["OKLO", "SMR"],
}

BASKET_MIN_MEMBERS = {
    "compute_chips": 3,
    "semiconductor_supply_chain": 3,
    "network_servers": 4,
    "hyperscalers": 3,
    "ai_software": 3,
    "datacenter_real_estate": 2,
    "neocloud_hosting": 2,
    "power_generation": 2,
    "grid_electrical": 4,
    "cooling": 2,
    "nuclear_supply_chain": 3,
    "advanced_nuclear": 2,
}

BASKET_LABELS = {
    "compute_chips": "AI compute chips",
    "semiconductor_supply_chain": "Foundries and semiconductor equipment",
    "network_servers": "Networking and servers",
    "hyperscalers": "Hyperscalers",
    "ai_software": "AI software and applications",
    "datacenter_real_estate": "Data-center real estate",
    "neocloud_hosting": "Neocloud and hosting",
    "power_generation": "Power generation",
    "grid_electrical": "Grid and electrical equipment",
    "cooling": "Cooling and thermal management",
    "nuclear_supply_chain": "Nuclear fuel and services",
    "advanced_nuclear": "Advanced nuclear developers",
}

FACTOR_BASKET_OVERLAP = {
    "SEMI": ["compute_chips", "semiconductor_supply_chain"],
    "SEMI_SOXX": ["compute_chips", "semiconductor_supply_chain"],
    "SEMI_SOXQ": ["compute_chips", "semiconductor_supply_chain"],
    "ROBO": ["compute_chips", "network_servers"],
    "SOFT": ["hyperscalers", "ai_software"],
    "CLOUD": ["hyperscalers", "ai_software", "neocloud_hosting"],
    "INFRA": ["datacenter_real_estate", "neocloud_hosting"],
    "UTIL": ["power_generation"],
    "POWER": ["power_generation"],
    "GRID": ["grid_electrical", "cooling"],
    "CAPEX": ["grid_electrical"],
    "URANIUM": ["nuclear_supply_chain", "advanced_nuclear"],
    "URANIUM_MINERS": ["nuclear_supply_chain"],
}

BASKET_TICKERS = sorted({ticker for names in BASKET_MEMBERS.values() for ticker in names})
