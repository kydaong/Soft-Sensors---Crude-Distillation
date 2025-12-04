import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CDUDataGenerator:
    """
    Physics-informed CDU data generator
    Follows mass balance, energy balance, and vapor-liquid equilibrium principles
    """
    
    def __init__(self, random_seed=42):
        np.random.seed(random_seed)
        
        # Physical constants
        self.R = 8.314  # Gas constant J/(mol·K)
        self.crude_mw = 200  # Average molecular weight of crude (g/mol)
        self.cp_crude = 2.5  # Specific heat kJ/(kg·K)
        
        # Column design parameters
        self.n_trays = 40
        self.column_pressure_top = 0.15  # MPa (absolute)
        self.column_pressure_bottom = 0.25  # MPa
        
        # Product cut points (temperature ranges)
        # TBP (True boiling points - a range for each product) 
        self.product_cuts = {
            'light_naphtha': {'TBP': (30, 90), 'density': (0.64, 0.68)},  # C5-C7
            'heavy_naphtha': {'TBP': (90, 180), 'density': (0.70, 0.880)}, # C7-C11
            'kerosene': {'TBP': (180, 240), 'density': (0.78, 0.82)},     # C11-C14
            'diesel': {'TBP': (240, 350), 'density': (0.82, 0.90)},       # C14-C20
        }
        
        # Antoine equation parameters for different cuts (A, B, C)
        #Antoine equation to calculate the vapor pressure as a function of temperature for each compound 
        # log10(P_mmHg) = A - B/(T_C + C)
        #eg: light naphtha - A = 6.9 , B = 1200, C = 230
        self.antoine_params = {
            'light_naphtha': (6.90, 1200, 230),  # Similar to hexane
            'heavy_naphtha': (6.95, 1500, 200),  # Similar to octane
            'kerosene': (7.00, 1800, 180),       # Similar to dodecane
            'diesel': (7.05, 2100, 160),         # Similar to hexadecane
        }
        
    def generate_crude_properties(self, n_samples):
        """Generate varying crude oil properties"""
        
        # Crude API gravity (lighter crude = higher API)
        api_gravity = np.random.uniform(28, 42, n_samples)  # Typical range
        
        # Specific gravity from API
        sg = 141.5 / (131.5 + api_gravity)
        
        # Sulfur content (weight %)
        sulfur_content = np.random.uniform(0.1, 2.5, n_samples)
        
        # Crude composition (approximate distillation yields)
        # These sum to approximately 100%
        lt_naphtha_yield = np.random.uniform(0.08, 0.15, n_samples)
        hv_naphtha_yield = np.random.uniform(0.10, 0.18, n_samples)
        kerosene_yield = np.random.uniform(0.12, 0.18, n_samples)
        diesel_yield = np.random.uniform(0.15, 0.25, n_samples)
        residue_yield = 1 - (lt_naphtha_yield + hv_naphtha_yield + 
                             kerosene_yield + diesel_yield)
        
        return {
            'api_gravity': api_gravity,
            'specific_gravity': sg,
            'sulfur_content': sulfur_content,
            'lt_naphtha_yield': lt_naphtha_yield,
            'hv_naphtha_yield': hv_naphtha_yield,
            'kerosene_yield': kerosene_yield,
            'diesel_yield': diesel_yield,
            'residue_yield': residue_yield
        }
    
    def calculate_vapor_pressure(self, temperature_c, product_type):
        """Calculate vapor pressure using Antoine equation"""
        A, B, C = self.antoine_params[product_type]
        log_p = A - B / (temperature_c + C)
        pressure_mmhg = 10 ** log_p
        pressure_mpa = pressure_mmhg * 0.000133322  # Convert to MPa
        return pressure_mpa
    

    # Calculate the point at which composition starts to boil at a given pressure
    def calculate_bubble_point(self, composition, pressure_mpa):
        """
        Calculate bubble point temperature for a mixture - point at which 1st bubble comes out by depressurising
        Simplified Raoult's law approach
        """
        # Initial guess
        T_guess = 150  # °C
        
        def bubble_point_eq(T):
            sum_ki_xi = 0
            for product, fraction in composition.items():
                if fraction > 0:
                    p_vap = self.calculate_vapor_pressure(T, product)
                    K_i = p_vap / pressure_mpa  # Equilibrium constant
                    sum_ki_xi += K_i * fraction
            return sum_ki_xi - 1.0
        
        try:
            T_bubble = fsolve(bubble_point_eq, T_guess)[0]
            return max(30, min(400, T_bubble))  # Constrain to realistic range
        except:
            return 200  # Fallback value
    
    #crude_props is crude properties defined by the generate_crude_properties function
    def generate_operating_conditions(self, n_samples, crude_props):
        """Generate realistic operating conditions"""
        
        data = {}
        
        # 1. FEED RATE (bbl/day converted to kg/h)
        # Typical refinery: 50,000 - 200,000 bbl/day
        feed_bbl_day = np.random.uniform(80000, 150000, n_samples)
        # 1 barrel = 159 liters, crude density ~850 kg/m³
        #data['feed_rate'] = feed_bbl_day * 159 * crude_props['specific_gravity'] * 850 / 24  # kg/h     ---- this is wrong formula after checking, excessive huge value 
        data['feed_rate'] = feed_bbl_day * 159 / 1000 * (crude_props['specific_gravity'] * 1000) / 24

        
        # 2. FEED TEMPERATURE (after preheat exchangers)
        # Typically 180-250°C before furnace
        data['feed_temp'] = np.random.uniform(180, 240, n_samples)
        
        # 3. FEED PRESSURE
        # Typically 1.5-2.5 MPa at column inlet
        data['feed_pressure'] = np.random.uniform(1.6, 2.2, n_samples)
        
        # 4. FURNACE OUTLET TEMPERATURE (flash zone temperature)
        # This is the key control - typically 340-380°C
        data['furnace_outlet_temp'] = np.random.uniform(345, 375, n_samples)
        
        # 5. COLUMN TOP PRESSURE
        data['top_pressure'] = np.random.uniform(0.12, 0.18, n_samples)  # MPa
        
        # 6. COLUMN TOP TEMPERATURE
        # Should be close to light naphtha bubble point
        # Typically 100-140°C
        data['top_temp'] = np.random.uniform(105, 135, n_samples)
        
        # Calculate product flowrates based on yields and feed rate
        for i in range(n_samples):
            feed = data['feed_rate'][i]
            
            # Product rates (mass balance)
            data.setdefault('lt_naphtha_rate', []).append(
                feed * crude_props['lt_naphtha_yield'][i]
            )
            data.setdefault('hv_naphtha_rate', []).append(
                feed * crude_props['hv_naphtha_yield'][i]
            )
            data.setdefault('kerosene_rate', []).append(
                feed * crude_props['kerosene_yield'][i]
            )
            data.setdefault('diesel_rate', []).append(
                feed * crude_props['diesel_yield'][i]
            )
            data.setdefault('residue_rate', []).append(
                feed * crude_props['residue_yield'][i]
            )
        
        # Convert lists to arrays
        for key in ['lt_naphtha_rate', 'hv_naphtha_rate', 'kerosene_rate', 
                    'diesel_rate', 'residue_rate']:
            data[key] = np.array(data[key])
        
        # 7. DISTILLATE RATE (overhead - light naphtha)
        data['distillate_rate'] = data['lt_naphtha_rate']
        
        # 8. BOTTOM RATE (residue)
        data['bottom_rate'] = data['residue_rate']
        
        # 9. REFLUX RATIO
        # Typical range: 2.0 - 6.0
        data['reflux_ratio'] = np.random.uniform(2.5, 5.5, n_samples)
        
        # 10. REFLUX RATE
        data['reflux_rate'] = data['distillate_rate'] * data['reflux_ratio']
        
        # 11. REBOILER DUTY (heat input)
        # Calculated from energy balance
        # Q = m * cp * ΔT + m * latent_heat   --- 2nd part to include latent heat energy needed to convert residues at column bottom back to vapor for reentry
        for i in range(n_samples):
            feed = data['feed_rate'][i]
            temp_rise = data['furnace_outlet_temp'][i] - data['feed_temp'][i]
            
            # Sensible heat
            sensible_heat = feed * self.cp_crude * temp_rise / 3600  # MW
            
            # Latent heat (approximation - ~15% of total)
            latent_heat = sensible_heat * 0.15
            
            total_duty = sensible_heat + latent_heat
            
            # Add some realistic variation
            total_duty *= np.random.uniform(0.95, 1.05)
            
            data.setdefault('reboiler_duty', []).append(total_duty)
        
        data['reboiler_duty'] = np.array(data['reboiler_duty'])
        
        # 12. CONDENSER DUTY (heat removal)
        # Should be similar to reboiler duty (energy balance)
        # Slightly less due to side product withdrawals
        data['condenser_duty'] = data['reboiler_duty'] * np.random.uniform(0.85, 0.95, n_samples)
        
        # 13. BOILUP RATE (vapor from reboiler)
        # Approximately 1.5-3.0 times bottom product rate
        data['boilup_rate'] = data['bottom_rate'] * np.random.uniform(1.8, 2.8, n_samples)
        
        # 14. BOILUP RATIO
        data['boilup_ratio'] = data['boilup_rate'] / data['bottom_rate']
        
        # 15. REBOILER VAPOR FRACTION
        # Fraction of liquid that vaporizes (0.3-0.5 typical)
        data['reboiler_vapor_fraction'] = np.random.uniform(0.32, 0.48, n_samples)
        
        # 16. PUMPAROUND FLOWRATE (intermediate heat removal)
        # Typically 2-4 times feed rate
        data['pumparound_rate'] = data['feed_rate'] * np.random.uniform(2.2, 3.8, n_samples)
        
        # 17. PUMPAROUND DUTY
        # Removes significant heat (30-40% of total)
        data['pumparound_duty'] = data['reboiler_duty'] * np.random.uniform(0.30, 0.42, n_samples)
        
        # Temperature profile at key trays
        # 18. KEROSENE DRAW TEMPERATURE (tray 25-30)
        data['kerosene_draw_temp'] = np.random.uniform(200, 230, n_samples)
        
        # 19. DIESEL DRAW TEMPERATURE (tray 15-20)
        data['diesel_draw_temp'] = np.random.uniform(270, 310, n_samples)
        
        # 20. FLASH ZONE TEMPERATURE (feed tray)
        data['flash_zone_temp'] = data['furnace_outlet_temp'] - np.random.uniform(5, 15, n_samples)
        
        return data
    
    def calculate_product_qualities(self, operating_data, crude_props, n_samples):
        """
        Calculate product quality parameters based on operating conditions
        Uses empirical correlations based on thermodynamics
        """
        
        qualities = {}
        
        # === LIGHT NAPHTHA QUALITIES ===
        
        # 1. Reid Vapor Pressure (RVP) - psi
        # Higher top temp → Lower RVP (less light ends)
        # Higher reflux ratio → Lower RVP (better separation)
        base_rvp = 12.0  # Target around 11-13 psi
        temp_effect = -0.15 * (operating_data['top_temp'] - 120)
        reflux_effect = -0.3 * (operating_data['reflux_ratio'] - 4.0)
        pressure_effect = 2.0 * (operating_data['top_pressure'] - 0.15)
        
        qualities['lt_naphtha_rvp'] = (
            base_rvp + temp_effect + reflux_effect + pressure_effect +
            np.random.normal(0, 0.3, n_samples)
        )
        qualities['lt_naphtha_rvp'] = np.clip(qualities['lt_naphtha_rvp'], 9, 15)
        
        # 2. Light Naphtha C5+ content (mol%)
        # Higher reflux → Higher C5+ purity
        base_c5_plus = 96.5
        reflux_effect = 0.4 * (operating_data['reflux_ratio'] - 4.0)
        temp_effect = -0.2 * (operating_data['top_temp'] - 120)
        
        qualities['lt_naphtha_c5_plus'] = (
            base_c5_plus + reflux_effect + temp_effect +
            np.random.normal(0, 0.5, n_samples)
        )
        qualities['lt_naphtha_c5_plus'] = np.clip(qualities['lt_naphtha_c5_plus'], 93, 99)
        
        # 3. Light Naphtha Final Boiling Point (FBP) - °C
        base_fbp = 85
        temp_effect = 0.25 * (operating_data['top_temp'] - 120)
        reflux_effect = -0.4 * (operating_data['reflux_ratio'] - 4.0)
        
        qualities['lt_naphtha_fbp'] = (
            base_fbp + temp_effect + reflux_effect +
            np.random.normal(0, 2, n_samples)
        )
        qualities['lt_naphtha_fbp'] = np.clip(qualities['lt_naphtha_fbp'], 75, 95)
        
        # === HEAVY NAPHTHA QUALITIES ===
        
        # 4. Heavy Naphtha Research Octane Number (RON)
        # Depends on crude type and operating severity
        base_ron = 65 + (crude_props['api_gravity'] - 35) * 0.8
        temp_effect = 0.15 * (operating_data['furnace_outlet_temp'] - 360)
        
        qualities['hv_naphtha_ron'] = (
            base_ron + temp_effect +
            np.random.normal(0, 1.5, n_samples)
        )
        qualities['hv_naphtha_ron'] = np.clip(qualities['hv_naphtha_ron'], 55, 75)
        
        # 5. Heavy Naphtha Sulfur Content (ppm)
        # Related to crude sulfur content
        base_sulfur = crude_props['sulfur_content'] * 3000  # Convert wt% to ppm
        temp_effect = -50 * (operating_data['furnace_outlet_temp'] - 360)
        
        qualities['hv_naphtha_sulfur'] = (
            base_sulfur + temp_effect +
            np.random.normal(0, 100, n_samples)
        )
        qualities['hv_naphtha_sulfur'] = np.clip(qualities['hv_naphtha_sulfur'], 50, 5000)
        
        # === KEROSENE QUALITIES ===
        
        # 6. Kerosene Flash Point - °C
        # Higher draw temperature → Higher flash point
        base_flash = 45
        temp_effect = 0.3 * (operating_data['kerosene_draw_temp'] - 215)
        rate_effect = -0.01 * (operating_data['kerosene_rate'] / 5000 - 1)
        
        qualities['kerosene_flash_point'] = (
            base_flash + temp_effect + rate_effect +
            np.random.normal(0, 2, n_samples)
        )
        qualities['kerosene_flash_point'] = np.clip(qualities['kerosene_flash_point'], 38, 55)
        
        # 7. Kerosene Freeze Point - °C
        # Lower is better (should be < -47°C for jet fuel)
        base_freeze = -50
        temp_effect = 0.2 * (operating_data['kerosene_draw_temp'] - 215)
        crude_effect = 0.5 * (crude_props['api_gravity'] - 35)
        
        qualities['kerosene_freeze_point'] = (
            base_freeze + temp_effect + crude_effect +
            np.random.normal(0, 1.5, n_samples)
        )
        qualities['kerosene_freeze_point'] = np.clip(qualities['kerosene_freeze_point'], -60, -40)
        
        # 8. Kerosene Smoke Point - mm
        # Higher is better (cleaner burning)
        base_smoke = 23
        temp_effect = 0.08 * (operating_data['furnace_outlet_temp'] - 360)
        crude_effect = 0.15 * (crude_props['api_gravity'] - 35)
        
        qualities['kerosene_smoke_point'] = (
            base_smoke + temp_effect + crude_effect +
            np.random.normal(0, 1, n_samples)
        )
        qualities['kerosene_smoke_point'] = np.clip(qualities['kerosene_smoke_point'], 18, 30)
        
        # === DIESEL QUALITIES ===
        
        # 9. Diesel Pour Point - °C
        # Should be low enough for cold weather operation
        base_pour = -5
        temp_effect = 0.15 * (operating_data['diesel_draw_temp'] - 290)
        crude_effect = 0.3 * (crude_props['api_gravity'] - 35)
        
        qualities['diesel_pour_point'] = (
            base_pour + temp_effect + crude_effect +
            np.random.normal(0, 2, n_samples)
        )
        qualities['diesel_pour_point'] = np.clip(qualities['diesel_pour_point'], -15, 5)
        
        # 10. Diesel Cetane Index
        # Higher is better for ignition quality
        base_cetane = 48 + (crude_props['api_gravity'] - 35) * 0.4
        temp_effect = 0.1 * (operating_data['diesel_draw_temp'] - 290)
        
        qualities['diesel_cetane_index'] = (
            base_cetane + temp_effect +
            np.random.normal(0, 1, n_samples)
        )
        qualities['diesel_cetane_index'] = np.clip(qualities['diesel_cetane_index'], 42, 58)
        
        # 11. Diesel Sulfur Content (ppm)
        base_sulfur = crude_props['sulfur_content'] * 4000
        temp_effect = -80 * (operating_data['furnace_outlet_temp'] - 360)
        
        qualities['diesel_sulfur'] = (
            base_sulfur + temp_effect +
            np.random.normal(0, 150, n_samples)
        )
        qualities['diesel_sulfur'] = np.clip(qualities['diesel_sulfur'], 100, 8000)
        
        # 12. Diesel Cloud Point - °C
        # Temperature at which wax crystals form
        base_cloud = 0
        temp_effect = 0.12 * (operating_data['diesel_draw_temp'] - 290)
        crude_effect = 0.25 * (crude_props['api_gravity'] - 35)
        
        qualities['diesel_cloud_point'] = (
            base_cloud + temp_effect + crude_effect +
            np.random.normal(0, 1.5, n_samples)
        )
        qualities['diesel_cloud_point'] = np.clip(qualities['diesel_cloud_point'], -10, 8)
        
        return qualities
    
    def add_realistic_noise_and_dynamics(self, data, n_samples):
        """
        Add measurement noise and process dynamics
        - Sensor drift
        - Random fluctuations
        - Autocorrelation (process inertia)
        """
        
        # Noise levels for different types of measurements
        noise_std = {
            'flowrate': 0.02,      # 2% noise
            'temperature': 0.5,    # 0.5°C noise
            'pressure': 0.01,      # 0.01 MPa noise
            'duty': 0.03,          # 3% noise
            'ratio': 0.05,         # 5% noise
            'quality': 0.02,       # 2% noise for quality parameters
        }
        
        # Add autocorrelation (AR(1) process)
        alpha = 0.7  # Autocorrelation coefficient
        
        for key, values in data.items():
            # Determine noise type
            if 'rate' in key or 'flow' in key:
                std = noise_std['flowrate']
            elif 'temp' in key:
                std = noise_std['temperature']
            elif 'pressure' in key:
                std = noise_std['pressure']
            elif 'duty' in key:
                std = noise_std['duty']
            elif 'ratio' in key:
                std = noise_std['ratio']
            else:
                std = noise_std['quality']
            
            # Generate autocorrelated noise
            noise = np.zeros(n_samples)
            noise[0] = np.random.normal(0, std * np.abs(values[0]))
            
            for i in range(1, n_samples):
                noise[i] = alpha * noise[i-1] + np.random.normal(0, std * np.abs(values[i]))
            
            data[key] = values + noise
        
        return data
    
    def generate_dataset(self, n_samples=5000, add_timestamps=True):
        """
        Main function to generate complete CDU dataset
        
        Parameters:
        -----------
        n_samples : int
            Number of data points to generate
        add_timestamps : bool
            Whether to add timestamps (2-hour intervals)
        
        Returns:
        --------
        pd.DataFrame : Complete dataset with features and targets
        """
        
        print(f"Generating {n_samples} samples of CDU operational data...")
        
        # Step 1: Generate crude properties
        print("Step 1/5: Generating crude oil properties...")
        crude_props = self.generate_crude_properties(n_samples)
        
        # Step 2: Generate operating conditions
        print("Step 2/5: Generating operating conditions (following mass/energy balance)...")
        operating_data = self.generate_operating_conditions(n_samples, crude_props)
        
        # Step 3: Calculate product qualities
        print("Step 3/5: Calculating product qualities (following thermodynamics)...")
        quality_data = self.calculate_product_qualities(operating_data, crude_props, n_samples)
        
        # Step 4: Add realistic noise and dynamics
        print("Step 4/5: Adding measurement noise and process dynamics...")
        operating_data = self.add_realistic_noise_and_dynamics(operating_data, n_samples)
        quality_data = self.add_realistic_noise_and_dynamics(quality_data, n_samples)
        
        # Step 5: Combine into DataFrame
        print("Step 5/5: Combining data into DataFrame...")
        
        # Combine all dictionaries
        all_data = {**operating_data, **quality_data}
        
        # Add crude properties
        for key, values in crude_props.items():
            all_data[key] = values
        
        df = pd.DataFrame(all_data)
        
        # Add timestamps if requested
        if add_timestamps:
            start_time = datetime(2023, 1, 1, 0, 0, 0)
            timestamps = [start_time + timedelta(hours=2*i) for i in range(n_samples)]
            df.insert(0, 'timestamp', timestamps)
        
        # Ensure no negative values where they shouldn't exist
        for col in df.columns:
            if col != 'timestamp' and 'temp' not in col and 'point' not in col:
                df[col] = df[col].clip(lower=0)
        
        print(f"\n✓ Dataset generated successfully!")
        print(f"  Shape: {df.shape}")
        print(f"  Features: {len([c for c in df.columns if c not in self._get_target_columns()])}")
        print(f"  Targets: {len(self._get_target_columns())}")
        
        return df
    
    def _get_target_columns(self):
        """Return list of target (quality) columns"""
        return [
            'lt_naphtha_rvp', 'lt_naphtha_c5_plus', 'lt_naphtha_fbp',
            'hv_naphtha_ron', 'hv_naphtha_sulfur',
            'kerosene_flash_point', 'kerosene_freeze_point', 'kerosene_smoke_point',
            'diesel_pour_point', 'diesel_cetane_index', 'diesel_sulfur', 'diesel_cloud_point'
        ]
    
    def get_feature_columns(self, df):
        """Return list of feature (input) columns"""
        exclude = ['timestamp'] + self._get_target_columns()
        return [col for col in df.columns if col not in exclude]
    
    def save_dataset(self, df, filepath):
        """Save dataset to CSV"""
        df.to_csv(filepath, index=False)
        print(f"✓ Dataset saved to: {filepath}")
    
    def generate_train_test_split(self, df, test_size=0.2, val_size=0.1):
        """
        Split data chronologically for time-series
        
        Returns:
        --------
        train_df, val_df, test_df
        """
        n = len(df)
        train_end = int(n * (1 - test_size - val_size))
        val_end = int(n * (1 - test_size))
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        print(f"\nDataset split:")
        print(f"  Training: {len(train_df)} samples ({len(train_df)/n*100:.1f}%)")
        print(f"  Validation: {len(val_df)} samples ({len(val_df)/n*100:.1f}%)")
        print(f"  Test: {len(test_df)} samples ({len(test_df)/n*100:.1f}%)")
        
        return train_df, val_df, test_df
    



    if __name__ == "__main__":
    
    # Initialize generator
    generator = CDUDataGenerator(random_seed=42)
    
    # Generate dataset
    df = generator.generate_dataset(n_samples=5000, add_timestamps=True)
    
    # Get feature and target columns
    feature_cols = generator.get_feature_columns(df)
    target_cols = generator._get_target_columns()
    
    print(f"\n{'='*60}")
    print("FEATURE COLUMNS (Inputs):")
    print(f"{'='*60}")
    for i, col in enumerate(feature_cols, 1):
        print(f"{i:2d}. {col}")
    
    print(f"\n{'='*60}")
    print("TARGET COLUMNS (Outputs to Predict):")
    print(f"{'='*60}")
    for i, col in enumerate(target_cols, 1):
        print(f"{i:2d}. {col}")
    
    # Display sample statistics
    print(f"\n{'='*60}")
    print("SAMPLE STATISTICS:")
    print(f"{'='*60}")
    print("\nOperating Conditions (mean ± std):")
    print(f"  Feed Rate: {df['feed_rate'].mean():.0f} ± {df['feed_rate'].std():.0f} kg/h")
    print(f"  Feed Temp: {df['feed_temp'].mean():.1f} ± {df['feed_temp'].std():.1f} °C")
    print(f"  Furnace Outlet: {df['furnace_outlet_temp'].mean():.1f} ± {df['furnace_outlet_temp'].std():.1f} °C")
    print(f"  Reflux Ratio: {df['reflux_ratio'].mean():.2f} ± {df['reflux_ratio'].std():.2f}")
    
    print("\nProduct Qualities (mean ± std):")
    print(f"  Lt Naphtha RVP: {df['lt_naphtha_rvp'].mean():.2f} ± {df['lt_naphtha_rvp'].std():.2f} psi")
    print(f"  Kerosene Flash: {df['kerosene_flash_point'].mean():.1f} ± {df['kerosene_flash_point'].std():.1f} °C")
    print(f"  Diesel Cetane: {df['diesel_cetane_index'].mean():.1f} ± {df['diesel_cetane_index'].std():.1f}")
    
    # Split dataset
    train_df, val_df, test_df = generator.generate_train_test_split(df)
    
    # Save datasets
    generator.save_dataset(df, "D:/Projects/soft_sensors_CDU/datasets/cdu_full_dataset.csv")
    generator.save_dataset(train_df, "D:/Projects/soft_sensors_CDU/datasets/cdu_train_dataset.csv")
    generator.save_dataset(val_df, "D:/Projects/soft_sensors_CDU/datasets/val_dataset.csv")
    generator.save_dataset(test_df, "D:/Projects/soft_sensors_CDU/datasets/cdu_test_dataset.csv")
    
    print(f"\n{'='*60}")
    print("✓ ALL DATASETS SAVED SUCCESSFULLY!")
    print(f"{'='*60}")
    


