import React, { useState } from 'react';
import {
  User,
  Shield,
  Key,
  Mail,
  CheckCircle,
  X,
  Compass,
  Sparkles,
} from 'lucide-react';
import { UserProfile } from '../../types';
import { saveStoredUser } from '../../services/storageService';

interface AuthModalProps {
  currentUser: UserProfile;
  onUpdateUser: (user: UserProfile) => void;
  onClose: () => void;
}

export const AuthModal: React.FC<AuthModalProps> = ({
  currentUser,
  onUpdateUser,
  onClose,
}) => {
  const [name, setName] = useState(currentUser.name);
  const [email, setEmail] = useState(currentUser.email);
  const [role, setRole] = useState<'tourist' | 'admin'>(currentUser.role);

  const handleSaveProfile = (e: React.FormEvent) => {
    e.preventDefault();
    const updated: UserProfile = {
      id: currentUser.id,
      name,
      email,
      role,
    };
    saveStoredUser(updated);
    onUpdateUser(updated);
    onClose();
  };

  const handleQuickLogin = (roleType: 'tourist' | 'admin') => {
    const user: UserProfile =
      roleType === 'admin'
        ? {
            id: 'admin_user',
            name: 'GIS Administrator',
            email: 'admin@tourexplore.io',
            role: 'admin',
          }
        : {
            id: 'tourist_user',
            name: 'Rajesh Sharma',
            email: 'rajesh.explorer@gmail.com',
            role: 'tourist',
          };

    saveStoredUser(user);
    onUpdateUser(user);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-xs">
      <div className="bg-white rounded-2xl shadow-2xl max-w-md w-full overflow-hidden border border-stone-200">
        {/* Header */}
        <div className="p-5 border-b border-stone-100 flex items-center justify-between bg-stone-50/60">
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-brand-100 text-brand-800">
              <User className="w-5 h-5 text-brand-700" />
            </span>
            <h3 className="font-serif font-bold text-lg text-stone-900">
              User Profile & Authentication
            </h3>
          </div>
          <button
            onClick={onClose}
            className="text-stone-400 hover:text-stone-700 p-1.5 rounded-lg hover:bg-stone-100"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="p-6 space-y-5">
          {/* Quick Demo Switchers */}
          <div>
            <span className="text-[10px] font-bold text-stone-400 uppercase tracking-wider block mb-2">
              Instant 1-Click Demo Profiles
            </span>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <button
                type="button"
                onClick={() => handleQuickLogin('tourist')}
                className="p-3 bg-stone-50 hover:bg-earth-100/70 rounded-xl border border-stone-200 text-left transition cursor-pointer"
              >
                <div className="font-bold text-stone-800">Tourist Explorer</div>
                <div className="text-[10px] text-stone-500 mt-0.5">
                  Plan itineraries & budget
                </div>
              </button>

              <button
                type="button"
                onClick={() => handleQuickLogin('admin')}
                className="p-3 bg-stone-900 hover:bg-black text-white rounded-xl text-left transition cursor-pointer"
              >
                <div className="font-bold text-amber-300">Administrator</div>
                <div className="text-[10px] text-stone-300 mt-0.5">
                  Manage resorts & GIS cache
                </div>
              </button>
            </div>
          </div>

          <div className="relative flex py-1 items-center">
            <div className="flex-grow border-t border-stone-200"></div>
            <span className="flex-shrink mx-3 text-stone-400 text-[10px] uppercase font-bold">
              Or Customize Profile
            </span>
            <div className="flex-grow border-t border-stone-200"></div>
          </div>

          <form onSubmit={handleSaveProfile} className="space-y-4 text-xs">
            <div>
              <label className="block font-semibold text-stone-700 mb-1">
                Full Name
              </label>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
              />
            </div>

            <div>
              <label className="block font-semibold text-stone-700 mb-1">
                Email Address
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
              />
            </div>

            <div>
              <label className="block font-semibold text-stone-700 mb-1">
                Access Role
              </label>
              <select
                value={role}
                onChange={(e) => setRole(e.target.value as any)}
                className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white font-medium"
              >
                <option value="tourist">Tourist (Trip Planner & Explorer)</option>
                <option value="admin">Administrator (Resort & GIS Catalog Manager)</option>
              </select>
            </div>

            <button
              type="submit"
              className="w-full py-2.5 bg-brand-600 hover:bg-brand-700 text-white font-bold rounded-xl shadow-xs transition cursor-pointer"
            >
              Update Profile
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};
