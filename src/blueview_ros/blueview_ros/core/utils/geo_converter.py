import numpy as np
from pyproj import Transformer
from config import cfg_data


class GeoConverter:
    def __init__(self, config_data = cfg_data):

        geo_cfg = config_data.geographic
        epsg = geo_cfg.get('epsg', 4326)
        hemisphere = geo_cfg.get('hemisphere', 326)
        zone = geo_cfg.get('zone', 30)

        hem_zone = f"epsg:{hemisphere}{zone}"

        self.transformer = Transformer.from_crs(

            f"epsg:{epsg}",
            hem_zone,
            always_xy = True
        )

    def ll2utm(self, lat, lon):

        x, y = self.transformer.transform(lon, lat, direction = 'FORWARD')
        return x,y

    def utm2ll(self, x, y):
        lon, lat = self.transformer.transform(x,y,direction = 'INVERSE')
        return lat, lon
# geo referencing step : get_utim_img and get_cable_img
    def get_utm_img(self, lims_mos, img_full_shape, iping, x_FLS, y_FLS, dx):
        """
        mosaic image to UTM vector
        """
        H, W = img_full_shape
        x_UTM_tout = (np.linspace(-W / 2.0, W / 2.0, W) * dx
                      + float(x_FLS[iping]))                               
        y_UTM_tout = (np.linspace(-H / 2.0, H / 2.0, H) * dx
                      + float(y_FLS[iping]))                               
        imini, imaxi, jmini, jmaxi = lims_mos
        
        x_utm_img  = x_UTM_tout[jmini : jmaxi]                             
        y_utm_img  = y_UTM_tout[H - imaxi : H - imini]                     
        return x_utm_img, y_utm_img

    def get_cable_img(self, x_utm_cable, y_utm_cable, x_utm_img, y_utm_img):
        """
        cable UTM coordinate to image range filtering
        """
        x_cable_ds = x_utm_cable - float(np.min(x_utm_img))               
        y_cable_ds = y_utm_cable - float(np.min(y_utm_img))               
        x_maxi     = float(np.max(x_utm_img) - np.min(x_utm_img))        
        y_maxi     = float(np.max(y_utm_img) - np.min(y_utm_img))         
        ind_cable  = np.where(
            (x_cable_ds >= 0.0) & (x_cable_ds <= x_maxi) &
            (y_cable_ds >= 0.0) & (y_cable_ds <= y_maxi)
        )[0]                                                               
        return ind_cable, x_cable_ds[ind_cable], y_cable_ds[ind_cable]    


# before geo referencing, reverse the img if the flag_rotate == 1
    def reverse_rotate_to_geo(self, lims_mos, img_full_shape, c, img_det_mask, img_son_display, img_det_display, cap_cable):
        from processing.mosaic import imrotate
        H_full, W_full = img_full_shape
        imini_r, imaxi_r, jmini_r, jmaxi_r = lims_mos

        c_full    = np.zeros((H_full, W_full), dtype=np.float32)
        mask_full = np.zeros((H_full, W_full), dtype=np.float32)
        son_full  = np.zeros((H_full, W_full), dtype=np.float32)
        det_full  = np.zeros((H_full, W_full), dtype=np.float32)
        
        c_full[imini_r:imaxi_r, jmini_r:jmaxi_r] = c
        mask_full[imini_r:imaxi_r, jmini_r:jmaxi_r] = img_det_mask
        son_full[imini_r:imaxi_r, jmini_r:jmaxi_r] = img_son_display
        det_full[imini_r:imaxi_r, jmini_r:jmaxi_r] = img_det_display

        reverse_angle = 90.0 - cap_cable
        c_geo = imrotate(c_full, reverse_angle)
        det_mask_geo = imrotate(mask_full, reverse_angle)
        son_geo = imrotate(son_full, reverse_angle)
        det_geo = imrotate(det_full, reverse_angle)
        det_mask_geo = (det_mask_geo > 0).astype(np.float32)

        rows_g, cols_g = np.where(det_mask_geo > 0)
        if len(rows_g) > 0 and len(cols_g) > 0:
            imini_g = int(rows_g.min())
            imaxi_g = int(rows_g.max()) + 1
            jmini_g = int(cols_g.min())
            jmaxi_g = int(cols_g.max()) + 1
            lims_mos = [imini_g, imaxi_g, jmini_g, jmaxi_g]
            c_geo = c_geo[imini_g:imaxi_g, jmini_g:jmaxi_g]
            det_mask_geo = det_mask_geo[imini_g:imaxi_g, jmini_g:jmaxi_g]
            son_geo = son_geo[imini_g:imaxi_g, jmini_g:jmaxi_g]
            det_geo = det_geo[imini_g:imaxi_g, jmini_g:jmaxi_g]

        return c_geo, det_mask_geo, son_geo, det_geo, lims_mos